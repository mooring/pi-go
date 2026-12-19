package retry

import (
	"errors"
	"testing"
)

// TestIsContextLength covers the provider wordings a context overflow
// actually arrives in. The llama.cpp case is the one that used to end the
// turn: a local OpenAI-compatible server answers 400 with
// exceed_context_size_error, which matched no terminal pattern, so nothing
// compacted and nothing retried — the run simply stopped.
func TestIsContextLength(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"llama.cpp exceed_context_size_error", providerErr(`POST "http://192.168.0.108:8080/v1/chat/completions": 400 Bad Request {"error":{"code":400,"message":"request (262336 tokens) exceeds the available context size (262144 tokens), try increasing it","type":"exceed_context_size_error"}}`), true},
		{"openai context_length_exceeded", providerErr(`400 Bad Request {"error":{"message":"This model's maximum context length is 262144 tokens. However, your messages resulted in 270000 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}`), true},
		{"anthropic prompt too long", providerErr("prompt is too long: 213462 tokens > 200000 maximum"), true},
		{"gemini transcript overflow", providerErr("The session's transcript exceeded the model's context size."), true},
		{"gemini token count", providerErr("The input token count (300000) exceeds the maximum number of tokens allowed (262144)."), true},
		{"fm window refusal", errors.New("the request is roughly 30409 tokens, over the 8192-token context window of `fm serve`"), true},
		{"generic 400", providerErr(`400 Bad Request {"message": "Invalid 'input[2].call_id': empty string."}`), false},
		{"rate limit", errors.New("429 Too Many Requests: rate limit exceeded, try again in 9s"), false},
		{"quota", providerErr("You exceeded your current quota, please check your plan and billing details."), false},
		{"unrecognized", errors.New("something broke"), false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := IsContextLength(tt.err); got != tt.want {
				t.Errorf("IsContextLength(%v) = %v, want %v", tt.err, got, tt.want)
			}
			if tt.want && IsTransient(tt.err) {
				t.Errorf("IsTransient(%v) = true; an overflow must never be retried unchanged", tt.err)
			}
		})
	}
}
