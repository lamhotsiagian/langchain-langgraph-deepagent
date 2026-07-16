"""Chapter 3 demo — Fallbacks, Retries, Rate Limiting, Caching, Async.

Four tabs, each producing *measured* numbers on your machine:
  1. Retry + fallback : a deliberately flaky model wrapped in with_retry,
                        then with_fallbacks to llama3.2.
  2. Rate limiting    : InMemoryRateLimiter smoothing a burst of calls.
  3. Caching          : identical prompt, cold vs warm latency.
  4. Async batching   : sequential loop vs abatch wall-clock comparison.
"""

import asyncio
import time

import streamlit as st
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableLambda

from core.llm import get_chat_model

st.set_page_config(page_title="Ch.3 Production Resilience", page_icon="🛡️", layout="wide")
st.title("Chapter 3 — Fallbacks, Retries, Caching & Async")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- Tab 1 ↔ §3.2 *`with_retry` and `with_fallbacks`* — run it and watch the "
        "flaky primary fail, retry, then fall back.\n"
        "- Tab 2 ↔ §3.4 *Client-side rate limiting*\n"
        "- Tab 3 ↔ §3.5 *Response caching* — second click should be ~instant.\n"
        "- Tab 4 ↔ §3.6 *Async & batching* — expect 2-4× speedup on 4 prompts."
    )

tab1, tab2, tab3, tab4 = st.tabs(
    ["1 · Retry + Fallback", "2 · Rate limiting", "3 · Caching", "4 · Async batching"])

# ---------------------------------------------------------------------------
# Tab 1 — retry then fallback
# ---------------------------------------------------------------------------
with tab1:
    st.markdown("The **primary** below fails twice before succeeding. `with_retry` "
                "absorbs transient failures; `with_fallbacks` catches total failure "
                "and reroutes to llama3.2.")
    fail_count = st.slider("Failures before primary succeeds", 0, 5, 2)

    if st.button("Run resilient chain", type="primary"):
        attempts = {"n": 0}

        def flaky_primary(prompt: str) -> str:
            """Stands in for a rate-limited / flapping provider."""
            attempts["n"] += 1
            if attempts["n"] <= fail_count:
                raise RuntimeError(f"503 from primary (attempt {attempts['n']})")
            return f"[primary] answered after {attempts['n']} attempts"

        log: list[str] = []

        def logged(fn):
            def inner(x):
                try:
                    out = fn(x)
                    log.append(f"✅ {out}")
                    return out
                except Exception as e:
                    log.append(f"❌ {e}")
                    raise
            return inner

        primary = RunnableLambda(logged(flaky_primary)).with_retry(
            stop_after_attempt=3,              # 1 call + 2 retries
            wait_exponential_jitter=True,      # decorrelated backoff
        )
        fallback = RunnableLambda(
            lambda p: "[fallback:llama3.2] " + get_chat_model().invoke(p).text[:200])
        chain = primary.with_fallbacks([fallback])

        result = chain.invoke("In one sentence: why do payment APIs need idempotency keys?")
        for line in log:
            st.text(line)
        st.success(result)
        if fail_count >= 3:
            st.info("Primary exhausted all 3 attempts → the fallback produced the answer.")

# ---------------------------------------------------------------------------
# Tab 2 — rate limiting
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("`InMemoryRateLimiter` blocks *client-side* until a token is available "
                "— you stop hammering the provider before it 429s you.")
    rps = st.slider("requests_per_second", 0.5, 5.0, 1.0, 0.5)
    n_calls = st.slider("Burst size", 2, 6, 4)

    if st.button("Fire burst through limiter"):
        limiter = InMemoryRateLimiter(
            requests_per_second=rps,
            check_every_n_seconds=0.05,
            max_bucket_size=1,          # no burst credit: strictly paced
        )
        model = get_chat_model(rate_limiter=limiter)
        t0 = time.perf_counter()
        rows = []
        for i in range(n_calls):
            t_start = time.perf_counter() - t0
            model.invoke("Reply with the single word: ok")
            rows.append({"call": i + 1, "started_at_s": round(t_start, 2),
                         "finished_at_s": round(time.perf_counter() - t0, 2)})
        st.dataframe(rows, width="stretch")
        st.caption(f"Calls are spaced ≈{1/rps:.1f}s apart — the limiter, not the "
                   "provider, is pacing you.")

# ---------------------------------------------------------------------------
# Tab 3 — caching
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("Exact-match response cache: same (model, params, prompt) → stored "
                "answer, zero tokens billed, ~0 ms latency.")
    if "ch3_cache_installed" not in st.session_state:
        set_llm_cache(InMemoryCache())
        st.session_state.ch3_cache_installed = True

    cache_prompt = st.text_input("Prompt", "Explain settlement T+2 in one sentence.")
    if st.button("Invoke (twice to see the hit)"):
        model = get_chat_model(temperature=0)   # deterministic → cacheable
        t0 = time.perf_counter()
        answer = model.invoke(cache_prompt)
        elapsed = time.perf_counter() - t0
        st.write(answer.text)
        st.metric("Latency", f"{elapsed*1000:.0f} ms")
        st.caption("Click again with the same prompt: the second call is served "
                   "from InMemoryCache. Change one character and it's a miss.")

# ---------------------------------------------------------------------------
# Tab 4 — async batching
# ---------------------------------------------------------------------------
with tab4:
    st.markdown("`abatch` issues all requests concurrently; `max_concurrency` caps "
                "the fan-out so you respect provider limits.")
    prompts = [
        "One sentence: what is a chargeback?",
        "One sentence: what is an acquirer?",
        "One sentence: what is 3-D Secure?",
        "One sentence: what is an idempotency key?",
    ]
    st.code("\n".join(prompts), language=None)

    if st.button("Race: sequential vs abatch", type="primary"):
        model = get_chat_model()

        t0 = time.perf_counter()
        seq = [model.invoke(p) for p in prompts]
        t_seq = time.perf_counter() - t0

        async def run_batch():
            return await model.abatch(prompts, config={"max_concurrency": 4})

        t0 = time.perf_counter()
        par = asyncio.run(run_batch())
        t_par = time.perf_counter() - t0

        c1, c2, c3 = st.columns(3)
        c1.metric("Sequential", f"{t_seq:.1f} s")
        c2.metric("abatch(4)", f"{t_par:.1f} s")
        c3.metric("Speedup", f"{t_seq/max(t_par, 1e-6):.1f}×")
        with st.expander("Answers"):
            for p, a in zip(prompts, par):
                st.markdown(f"**{p}**\n\n{a.text}")
        st.caption("On a single local GPU the speedup comes from request pipelining; "
                   "against a hosted API it approaches the concurrency factor.")
