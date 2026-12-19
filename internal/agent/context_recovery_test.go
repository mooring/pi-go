package agent

import (
	"context"
	"errors"
	"iter"
	"strings"
	"sync"
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/genai"
)

func recoveryTextEvent(text string) *session.Event {
	ev := &session.Event{Author: "model"}
	ev.Content = genai.NewContentFromText(text, genai.RoleModel)
	return ev
}

func collectRun(seq iter.Seq2[*session.Event, error]) (texts []string, errs []error) {
	for ev, err := range seq {
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if ev == nil || ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
	}
	return texts, errs
}

// A turn that outgrows the window mid-flight — many tool calls in one turn,
// so the pre-turn compaction check never saw it coming — must compact and
// resume, not end the run. The events already yielded stay yielded; the
// resumed run continues from a continuation prompt, not the original one,
// so completed tool calls are not replayed.
func TestRecoverContextRunCompactsAndResumes(t *testing.T) {
	overflow := errors.New("request (262336 tokens) exceeds the available context size (262144 tokens), try increasing it")
	var prompts []string
	runFn := func(prompt string) iter.Seq2[*session.Event, error] {
		prompts = append(prompts, prompt)
		return func(yield func(*session.Event, error) bool) {
			if len(prompts) == 1 {
				yield(recoveryTextEvent("working"), nil)
				yield(nil, overflow)
				return
			}
			yield(recoveryTextEvent("resumed and done"), nil)
		}
	}
	recoveries := 0
	recoverFn := func() (bool, error) {
		recoveries++
		return true, nil
	}

	texts, errs := collectRun(recoverContextRun(runFn, "do the task", recoverFn))

	if len(errs) != 0 {
		t.Fatalf("errs = %v, want the overflow swallowed by recovery", errs)
	}
	if got := strings.Join(texts, ","); got != "working,resumed and done" {
		t.Errorf("texts = %q, want both attempts' events in order", got)
	}
	if recoveries != 1 {
		t.Errorf("recoveries = %d, want 1", recoveries)
	}
	if len(prompts) != 2 || prompts[0] != "do the task" || prompts[1] == prompts[0] {
		t.Errorf("prompts = %q, want original then a distinct continuation", prompts)
	}
}

// Providers also report the failure as a content-less error event rather
// than an iterator error. That shape must recover the same way, and the
// error event itself must not reach the consumer when recovery succeeds.
func TestRecoverContextRunHandlesErrorEvent(t *testing.T) {
	runFn := func(prompt string) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			if prompt == "do the task" {
				yield(&session.Event{
					ErrorCode:    "STREAM_ERROR",
					ErrorMessage: "400 Bad Request: exceed_context_size_error",
				}, nil)
				return
			}
			yield(recoveryTextEvent("done"), nil)
		}
	}
	texts, errs := collectRun(recoverContextRun(runFn, "do the task", func() (bool, error) { return true, nil }))
	if len(errs) != 0 {
		t.Fatalf("errs = %v, want none", errs)
	}
	if got := strings.Join(texts, ","); got != "done" {
		t.Errorf("texts = %q, want only the resumed run", got)
	}
}

// When compaction reclaims nothing, the original overflow is the honest
// result: surface it once instead of looping or inventing a new error.
func TestRecoverContextRunSurfacesOverflowWhenNothingReclaimed(t *testing.T) {
	overflow := errors.New("prompt is too long: 300000 tokens > 262144 maximum")
	runs := 0
	runFn := func(string) iter.Seq2[*session.Event, error] {
		runs++
		return func(yield func(*session.Event, error) bool) { yield(nil, overflow) }
	}
	_, errs := collectRun(recoverContextRun(runFn, "task", func() (bool, error) { return false, nil }))
	if runs != 1 {
		t.Errorf("runs = %d, want 1: no reclaim, no resume", runs)
	}
	if len(errs) != 1 || !errors.Is(errs[0], overflow) {
		t.Errorf("errs = %v, want the original overflow", errs)
	}
}

// A session that keeps overflowing after compaction gets a bounded number
// of recoveries, then the overflow surfaces. Unbounded would burn the
// summarizer forever on a tail that alone exceeds the window.
func TestRecoverContextRunIsBounded(t *testing.T) {
	overflow := errors.New("exceeds the available context size")
	runs, recoveries := 0, 0
	runFn := func(string) iter.Seq2[*session.Event, error] {
		runs++
		return func(yield func(*session.Event, error) bool) { yield(nil, overflow) }
	}
	_, errs := collectRun(recoverContextRun(runFn, "task", func() (bool, error) {
		recoveries++
		return true, nil
	}))
	if recoveries != maxContextRecoveries {
		t.Errorf("recoveries = %d, want %d", recoveries, maxContextRecoveries)
	}
	if runs != maxContextRecoveries+1 {
		t.Errorf("runs = %d, want %d", runs, maxContextRecoveries+1)
	}
	if len(errs) != 1 || !errors.Is(errs[0], overflow) {
		t.Errorf("errs = %v, want the final overflow surfaced once", errs)
	}
}

// Non-context failures are not compaction's business.
func TestRecoverContextRunPassesOtherErrorsThrough(t *testing.T) {
	boom := errors.New("401 Unauthorized")
	runFn := func(string) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) { yield(nil, boom) }
	}
	_, errs := collectRun(recoverContextRun(runFn, "task", func() (bool, error) {
		t.Error("recoverFn must not run for a non-context error")
		return true, nil
	}))
	if len(errs) != 1 || !errors.Is(errs[0], boom) {
		t.Errorf("errs = %v, want the original error", errs)
	}
}

// overflowOnceLLM rejects its first request the way llama.cpp does when the
// transcript outgrows the window, then answers normally — the shape of a
// turn that compacted and resumed.
type overflowOnceLLM struct {
	mu    sync.Mutex
	calls int
}

func (m *overflowOnceLLM) Name() string { return "overflow-once" }

func (m *overflowOnceLLM) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.calls++
	call := m.calls
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		if call == 1 {
			yield(nil, errors.New("400 Bad Request: request (262336 tokens) exceeds the available context size (262144 tokens), try increasing it"))
			return
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText("resumed and done", genai.RoleModel),
		}, nil)
	}
}

// End to end through Agent.Run: the overflow must trigger the recovery hook
// and the same Run call must deliver the resumed answer, with no error
// reaching the caller. This is the print-mode exit the user hit.
func TestAgentRunRecoversFromContextOverflow(t *testing.T) {
	llm := &overflowOnceLLM{}
	a, err := New(Config{Model: llm})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	recoveries := 0
	a.SetContextRecoveryHook(func(_ context.Context, _ string) (bool, error) {
		recoveries++
		return true, nil
	})

	ctx := t.Context()
	sessionID, _, err := a.CreateSession(ctx)
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}

	texts, errs := collectRun(a.Run(ctx, sessionID, "do the task"))
	if len(errs) != 0 {
		t.Fatalf("errs = %v, want the overflow recovered inside Run", errs)
	}
	if got := strings.Join(texts, ","); !strings.Contains(got, "resumed and done") {
		t.Errorf("texts = %q, want the resumed answer", got)
	}
	if recoveries != 1 {
		t.Errorf("recoveries = %d, want 1", recoveries)
	}
}
