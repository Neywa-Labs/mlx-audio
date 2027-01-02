"""Selected-token scores for autoregressive transcription models."""

import mlx.core as mx


def selected_logprob(logprobs: mx.array, token: int) -> float:
    # generate_step may subtract a rounded half-precision normalizer.
    # Correct only the reported score, leaving the sampled IDs intact.
    if logprobs.dtype in (mx.float16, mx.bfloat16):
        # On CPU a float32 reduction can lose the combined mass of
        # many unlikely tokens. Metal supports up to float32.
        dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        scores = logprobs.astype(dtype)
        return (scores[token] - mx.logsumexp(scores)).item()
    return logprobs[token].item()


def token_score_fields(pairs: list[tuple[int, float]]) -> dict:
    logprobs = [score for _, score in pairs]
    return {
        "token_ids": [token for token, _ in pairs],
        "token_logprobs": logprobs,
        "avg_logprob": sum(logprobs) / len(logprobs) if logprobs else None,
        "min_logprob": min(logprobs, default=None),
    }
