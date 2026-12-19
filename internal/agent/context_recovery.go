package agent

import (
	"context"
	"fmt"
	"iter"

	"google.golang.org/adk/v2/session"

	"github.com/dimetron/pi-go/internal/retry"
)

// ContextRecoveryHook force-compacts a session after the provider rejected
// a request for exceeding the context window. It reports whether context
// was actually reclaimed; only then is the turn resumed. Returning false
// (or an error) surfaces the original overflow to the caller.
//
// Auto-compaction installs it alongside the pre-turn hook. The pre-turn
// check alone cannot prevent every overflow: it runs once, before the
// turn, and a single turn's tool calls can grow the transcript past the
// window on their own — the runner's tool loop never re-checks. Without
// recovery that mid-turn overflow ended the run; in print mode the process
// simply exited with the task half done.
type ContextRecoveryHook func(ctx context.Context, sessionID string) (bool, error)

// SetContextRecoveryHook installs the hook run when a turn dies of a
// context-length rejection. Passing nil removes it.
func (a *Agent) SetContextRecoveryHook(h ContextRecoveryHook) {
	a.contextRecovery = h
}

// HasContextRecoveryHook reports whether a recovery hook is installed, so a
// caller can assert the wiring the same way HasPreTurnHook does.
func (a *Agent) HasContextRecoveryHook() bool {
	return a.contextRecovery != nil
}

// maxContextRecoveries bounds compact-and-resume attempts per turn. Two is
// enough for the shapes that occur: the first compaction reclaims the bulk,
// the second handles a kept tail that alone still exceeds the window. Past
// that, surfacing the overflow beats burning summarizer calls on a session
// compaction cannot save.
const maxContextRecoveries = 2

// contextContinuationPrompt resumes a turn after compaction. It is not the
// original prompt: that message is already in the transcript, and replaying
// it would re-run work the model already did. The summary compaction left
// behind carries the state; this only tells the model to pick it up.
const contextContinuationPrompt = "The conversation was auto-compacted after exceeding the model's context window. " +
	"Continue the task from where you left off, using the compaction summary and the recent messages above. " +
	"Do not repeat tool calls that already completed; re-read a file only if you need its current contents."

// recoverContextRun runs runFn, and when an attempt dies of a context-length
// rejection, compacts via recoverFn and resumes with the continuation
// prompt. Events already yielded stay yielded — tool calls that ran are not
// replayed, because the resumed run continues the same session rather than
// restarting the turn.
//
// A nil recoverFn, a recovery that reclaims nothing, or exhausting
// maxContextRecoveries surfaces the original overflow exactly once.
func recoverContextRun(
	runFn func(prompt string) iter.Seq2[*session.Event, error],
	prompt string,
	recoverFn func() (bool, error),
) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		current := prompt
		for recoveries := 0; ; {
			overflow, stopped := runContextAttempt(runFn(current), yield)
			if stopped {
				return
			}
			if overflow == nil {
				return
			}
			if recoverFn == nil || recoveries >= maxContextRecoveries {
				yield(nil, overflow)
				return
			}
			recoveries++
			reclaimed, err := recoverFn()
			if err != nil {
				yield(nil, fmt.Errorf("auto-compaction after context overflow failed: %w (original error: %v)", err, overflow))
				return
			}
			if !reclaimed {
				yield(nil, overflow)
				return
			}
			current = contextContinuationPrompt
		}
	}
}

// runContextAttempt forwards one attempt's events. It returns the
// context-length error that cut the attempt short, if any — whether the
// provider reported it as an iterator error or as a content-less error
// event — and whether the consumer stopped ranging, which ends everything.
func runContextAttempt(
	seq iter.Seq2[*session.Event, error],
	yield func(*session.Event, error) bool,
) (overflow error, stopped bool) {
	for ev, err := range seq {
		if err != nil {
			if retry.IsContextLength(err) {
				return err, false
			}
			yield(nil, err)
			return nil, true
		}
		if evErr := EventError(ev); evErr != nil && retry.IsContextLength(evErr) {
			// Do not yield the error event: if recovery succeeds the
			// consumer should never see a failure that was handled, and
			// if it does not, the overflow is yielded as an error below.
			return evErr, false
		}
		if !yield(ev, nil) {
			return nil, true
		}
	}
	return nil, false
}
