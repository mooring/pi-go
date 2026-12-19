// Package autocompact installs pi-go's two-stage context compaction: a
// pre-turn hook that sheds superseded tool results at the lower threshold
// and summarizes at the upper one, plus a recovery hook that force-compacts
// and resumes a turn the provider cut short for exceeding the window.
//
// It lives outside internal/cli so that every agent entry point can install
// the same hooks — the interactive TUI, the one-shot CLI, the ACP server and
// the piagent SDK. A long agent session re-sends its whole transcript on every
// turn, so an entry point without compaction pays that growth in full.
package autocompact

import (
	"context"
	"fmt"
	"sync"

	"github.com/dimetron/pi-go/internal/agent"
	"github.com/dimetron/pi-go/internal/logger"
	pisession "github.com/dimetron/pi-go/internal/session"
	"github.com/dimetron/pi-go/internal/tools"

	llmmodel "google.golang.org/adk/v2/model"
)

// ContextMeter reports how much of the model's context window the live
// transcript occupies. *guardrail.Tracker satisfies it, and so does [Meter];
// the interface is what keeps this package off internal/guardrail, which
// piagent may not reach even transitively.
//
// BodyTokens is the figure the thresholds are measured against: tokens after
// the stable cached prefix, so a large but fully-cached system prompt never
// pushes a session toward compaction on its own.
type ContextMeter interface {
	BodyTokens() int64
	ContextWindowSize() int64
	SetLastPromptTokens(int64)
}

// Deps are the pieces a compaction pass needs.
type Deps struct {
	SessionSvc *pisession.FileService
	Tracker    ContextMeter
	Deduper    *tools.ResultDeduper
	Cfg        pisession.AutoCompactConfig
	Log        *logger.Logger

	// SummarizerLLM writes the handoff summary. Nil falls back to a degraded
	// placeholder that names the files touched — lossy, but it still reclaims
	// the context rather than leaving the session stuck over budget.
	SummarizerLLM llmmodel.LLM

	// Notify surfaces the outcome to the user. Compaction silently discarding
	// history is exactly the kind of thing that should not be silent.
	Notify func(string)
}

// Install wires both compaction hooks onto ag: the pre-turn check and the
// context-overflow recovery. It reports whether anything was installed;
// when compaction cannot run — no session service, no token tracker, or
// disabled by config — it installs nothing and returns false.
//
// Every entry point goes through here so none can end up with the pre-turn
// check but not the recovery, or vice versa: that split is exactly how a
// session used to grow past the window mid-turn and simply stop.
func Install(ag *agent.Agent, deps Deps) bool {
	hook := BuildHook(deps)
	if hook == nil {
		return false
	}
	ag.SetPreTurnHook(hook)
	ag.SetContextRecoveryHook(BuildRecoveryHook(deps))
	return true
}

// BuildHook returns a pre-turn hook that runs the two-stage compaction.
// It returns nil when compaction cannot run — no session service, no token
// tracker, or disabled by config — so a caller can install the result
// unconditionally. It reads the body size — context after the stable cached prefix —
// from the token tracker, so a large but fully cached system prompt and tool
// block never trigger compaction on their own.
//
// The hook never aborts a turn on compaction failure: being unable to reclaim
// context is a degraded state, not a reason to refuse the user's request. The
// error is reported and the turn proceeds.
func BuildHook(deps Deps) agent.PreTurnHook {
	if !deps.canCompact() {
		return nil
	}

	// An unknown window is reported once rather than every turn: the hook is
	// inert for the whole session in that state, and repeating it each turn
	// would bury the notice it is trying to deliver.
	var warnUnknownWindow sync.Once

	return func(ctx context.Context, sessionID string) error {
		if sessionID == "" {
			return nil
		}
		if deps.Tracker.ContextWindowSize() <= 0 {
			// Compaction has no denominator, so the thresholds can never
			// fire. Saying so beats the alternative, which is a transcript
			// that grows until the provider rejects it with nothing having
			// warned anyone. The recovery hook still force-compacts if
			// that rejection arrives.
			warnUnknownWindow.Do(func() {
				deps.report("context window unknown for this model — auto-compaction thresholds are off; set context_window in ~/.pi-go/config.json")
			})
			return nil
		}
		_, _ = deps.compact(ctx, sessionID, false)
		return nil
	}
}

// BuildRecoveryHook returns the hook the agent runs when a turn dies of a
// context-length rejection: force-compact the session, thresholds and
// tracker estimate notwithstanding, and report whether context was
// reclaimed so the agent can resume the turn. It returns nil on the same
// terms as BuildHook.
func BuildRecoveryHook(deps Deps) agent.ContextRecoveryHook {
	if !deps.canCompact() {
		return nil
	}
	return func(ctx context.Context, sessionID string) (bool, error) {
		if sessionID == "" {
			return false, nil
		}
		return deps.compact(ctx, sessionID, true)
	}
}

func (d Deps) canCompact() bool {
	return d.SessionSvc != nil && d.Tracker != nil && d.Cfg.Enabled
}

// compact runs one compaction pass and reports whether it reclaimed
// context. A forced pass summarizes regardless of the thresholds — the
// provider has already proven the transcript does not fit — while an
// unforced pass lets Decide pick the stage, including none.
func (d Deps) compact(ctx context.Context, sessionID string, force bool) (bool, error) {
	body := d.Tracker.BodyTokens()
	window := d.Tracker.ContextWindowSize()
	if !force && d.Cfg.Decide(body, window) == pisession.CompactionNone {
		return false, nil
	}

	var summarizer pisession.Summarizer
	if d.SummarizerLLM != nil {
		summarizer = pisession.LLMSummarizer(ctx, d.SummarizerLLM)
	} else {
		summarizer = pisession.SimpleSummarizer
	}

	var outcome pisession.AutoCompactOutcome
	var err error
	if force {
		outcome, err = d.SessionSvc.ForceAutoCompact(
			sessionID, agent.AppName, agent.DefaultUserID,
			window, d.Cfg, summarizer,
		)
	} else {
		outcome, err = d.SessionSvc.AutoCompact(
			sessionID, agent.AppName, agent.DefaultUserID,
			body, window, d.Cfg, summarizer,
		)
	}
	if err != nil {
		d.report(fmt.Sprintf("Auto-compaction failed: %v (continuing without reclaiming context)", err))
		return false, err
	}
	if outcome.Action == pisession.CompactionNone {
		return false, nil
	}

	// Push the post-compaction token count back into the tracker so the
	// bottom context gauge reflects the reclaimed window on the next
	// render, rather than reading the pre-compaction number until the
	// next LLM response arrives. A summarizing rebuild also invalidates
	// dedup pointers into the old conversation, so the deduper must be
	// reset alongside it.
	//
	// SetLastPromptTokens also resets the cached-prefix baseline: the new
	// window has, by definition, a new stable prefix, and prior prefix
	// lengths no longer apply. (The bare ResetContextWindow we used to
	// call only on summarize missed the shed path entirely.)
	if int64(outcome.TokensAfter) >= 0 {
		d.Tracker.SetLastPromptTokens(int64(outcome.TokensAfter))
	}
	if outcome.Action == pisession.CompactionSummarize {
		d.Deduper.Reset()
	}

	if force {
		d.report("Context window exceeded — auto-compacted and resuming the turn. " + outcome.String())
	} else {
		d.report(outcome.String())
	}
	return true, nil
}

func (d Deps) report(msg string) {
	if d.Log != nil {
		d.Log.Info("auto-compact: " + msg)
	}
	if d.Notify != nil {
		d.Notify(msg)
	}
}
