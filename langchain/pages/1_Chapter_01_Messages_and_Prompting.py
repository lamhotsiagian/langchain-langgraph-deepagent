"""Chapter 1 demo — Messages, Prompts & Few-Shot Selection.

Three tabs:
  1. Message anatomy  — chat with llama3.2 and inspect the raw message objects.
  2. trim_messages    — watch the context window strategy drop old turns.
  3. Few-shot routing — SemanticSimilarityExampleSelector picks the nearest
                        labelled tickets (embedded with nomic-embed-text) and
                        the model classifies a new ticket from those examples.
"""

import streamlit as st
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from core.llm import get_chat_model, get_embeddings
from core.seed_data import CLASSIFIER_EXAMPLES, SAMPLE_TICKETS

st.set_page_config(page_title="Ch.1 Messages & Prompting", page_icon="✉️", layout="wide")
st.title("Chapter 1 — Messages, Prompts & Few-Shot Selection")

with st.expander("How this maps to the chapter"):
    st.markdown(
        "- **Tab 1** ↔ §1.2 *The message data layer* (`HumanMessage`, `AIMessage`, `ToolMessage`, content blocks)\n"
        "- **Tab 2** ↔ §1.3 *Managing the window with `trim_messages`*\n"
        "- **Tab 3** ↔ §1.4 *Few-shot prompting with semantic example selection*\n"
        "- **Tab 4** ↔ §1.5 *Output Parsers and JSON Repair*\n"
        "- Suggested inputs: the sample tickets in the sidebar of Tab 3."
    )

tab1, tab2, tab3, tab4 = st.tabs(["1 · Message anatomy", "2 · trim_messages", "3 · Few-shot routing", "4 · Output parsers"])

# ---------------------------------------------------------------------------
# Tab 1 — message anatomy: chat and inspect the raw objects
# ---------------------------------------------------------------------------
with tab1:
    st.markdown("Chat normally — then open the inspector to see the **actual objects** "
                "LangChain sends and receives. This is the data layer everything else builds on.")
    if "ch1_history" not in st.session_state:
        st.session_state.ch1_history = [
            SystemMessage(content="You are NimbusPay's concise support assistant.")
        ]

    for msg in st.session_state.ch1_history:
        if isinstance(msg, (HumanMessage, AIMessage)):
            with st.chat_message("user" if isinstance(msg, HumanMessage) else "assistant"):
                st.write(msg.content)

    if prompt := st.chat_input("Ask about payments, refunds, anything…", key="ch1_input"):
        st.session_state.ch1_history.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            model = get_chat_model(temperature=0.3)
            # Streaming: each chunk is an AIMessageChunk; st.write_stream
            # concatenates the text parts for display.
            response = st.write_stream(
                chunk.text for chunk in model.stream(st.session_state.ch1_history)
            )
        st.session_state.ch1_history.append(AIMessage(content=response))

    with st.expander("🔬 Message inspector — raw objects on the wire"):
        for i, m in enumerate(st.session_state.ch1_history):
            st.code(f"[{i}] {type(m).__name__}\n{m.model_dump_json(indent=2)[:600]}",
                    language="json")

# ---------------------------------------------------------------------------
# Tab 2 — trim_messages
# ---------------------------------------------------------------------------
with tab2:
    st.markdown("`trim_messages` enforces a token budget **before** the model call. "
                "Move the slider and watch which turns survive.")
    max_tokens = st.slider("Token budget", 40, 400, 120, step=20)

    demo_history = [
        SystemMessage(content="You are a support assistant."),
        HumanMessage(content="Hi, my payment failed this morning."),
        AIMessage(content="Sorry to hear that — can you share the payment ID?"),
        HumanMessage(content="It's pay_8f3k2. The card was charged but the order shows unpaid."),
        AIMessage(content="Thanks. I can see pay_8f3k2 settled but the webhook failed to deliver."),
        HumanMessage(content="So what happens now? Will it retry automatically?"),
        AIMessage(content="Yes — webhooks retry on a backoff schedule for 24 hours."),
        HumanMessage(content="Great. And how do I replay it manually if needed?"),
    ]

    trimmed = trim_messages(
        demo_history,
        max_tokens=max_tokens,
        strategy="last",              # keep the most recent turns
        token_counter=get_chat_model(),  # provider-accurate counting
        include_system=True,          # never drop the system prompt
        start_on="human",             # a valid history must start on a human turn
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Full history — {len(demo_history)} messages**")
        for m in demo_history:
            st.text(f"{type(m).__name__:>14}: {m.content[:64]}")
    with col_b:
        st.markdown(f"**After trim — {len(trimmed)} messages survive**")
        for m in trimmed:
            st.text(f"{type(m).__name__:>14}: {m.content[:64]}")
    st.caption("`strategy='last'` + `include_system=True` + `start_on='human'` is the "
               "production default: keep the system prompt, keep the freshest turns, "
               "and never hand the model a history that starts mid-exchange.")

# ---------------------------------------------------------------------------
# Tab 3 — semantic few-shot classification
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("The selector embeds all labelled examples once, then per query picks "
                "the **k nearest** to build the prompt. Classification quality tracks "
                "example relevance, not example count.")

    k = st.slider("Examples per prompt (k)", 1, 6, 3)
    st.sidebar.markdown("**Try these tickets**")
    for t in SAMPLE_TICKETS:
        st.sidebar.code(t, language=None)

    @st.cache_resource(show_spinner="Embedding examples with nomic-embed-text…")
    def build_selector(k_: int) -> SemanticSimilarityExampleSelector:
        return SemanticSimilarityExampleSelector.from_examples(
            CLASSIFIER_EXAMPLES,
            get_embeddings(),
            InMemoryVectorStore,
            k=k_,
            input_keys=["ticket"],
        )

    ticket = st.text_input("Support ticket to classify",
                           "Payouts are landing a day late since Monday")
    if st.button("Classify", type="primary"):
        selector = build_selector(k)
        chosen = selector.select_examples({"ticket": ticket})

        few_shot = FewShotChatMessagePromptTemplate(
            example_prompt=ChatPromptTemplate.from_messages(
                [("human", "{ticket}"), ("ai", "{label}")]
            ),
            examples=chosen,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Classify the support ticket into exactly one label: "
                       "refunds, api, settlement, risk, hr, sre. Reply with the label only."),
            few_shot,
            ("human", "{ticket}"),
        ])
        chain = prompt | get_chat_model(temperature=0)
        result = chain.invoke({"ticket": ticket})

        st.success(f"Predicted label: **{result.text.strip()}**")
        st.markdown("**Examples the selector chose (nearest first):**")
        for ex in chosen:
            st.text(f"  {ex['label']:<12} ← {ex['ticket']}")

# ---------------------------------------------------------------------------
# Tab 4 — Output parsers & JSON repair
# ---------------------------------------------------------------------------
with tab4:
    st.markdown("Compare standard JSON parsing against a custom **OutputFixingParser** designed to repair malformed outputs dynamically.")
    
    from typing import Any
    from langchain_core.output_parsers import BaseOutputParser, JsonOutputParser
    
    class OutputFixingParser(BaseOutputParser):
        parser: BaseOutputParser
        llm: Any

        def __init__(self, parser: BaseOutputParser, llm: Any):
            super().__init__(parser=parser, llm=llm)

        def parse(self, text: str) -> Any:
            try:
                return self.parser.parse(text)
            except Exception as e:
                st.warning(f"Base parser failed: {e}. Requesting repair model...")
                fix_prompt = (
                    f"Correct this malformed JSON to conform to the original schema.\n"
                    f"Error: {e}\nRaw String: {text}\n"
                    f"Respond with only the valid corrected JSON object, no conversational text."
                )
                fixed = self.llm.invoke(fix_prompt).text.strip()
                if fixed.startswith("```"):
                    fixed = fixed.split("```")[1]
                    if fixed.startswith("json"):
                        fixed = fixed[4:]
                    fixed = fixed.strip()
                st.info(f"Repair model suggested: `{fixed}`")
                return self.parser.parse(fixed)

    from pydantic import BaseModel, Field
    
    class RefundClassification(BaseModel):
        reason: str = Field(description="Explanation of classification")
        is_refund_request: bool = Field(description="True if asking for a refund")

    raw_input = st.text_area(
        "Malformed JSON string to parse",
        '{\n  "reason": "Customer is unhappy with delivery delays and asks for their money back",\n  "is_refund_request": true\n-- missing closing bracket',
        key="ch1_parser_input"
    )
    
    parser_type = st.radio("Parsing Strategy", ["Standard JsonOutputParser", "OutputFixingParser (Auto-Repair)"], key="ch1_parser_type")
    
    if st.button("Parse output", type="primary", key="ch1_parser_btn"):
        base_parser = JsonOutputParser(pydantic_object=RefundClassification)
        model = get_chat_model(temperature=0)
        
        if parser_type == "Standard JsonOutputParser":
            try:
                parsed = base_parser.parse(raw_input)
                st.success("Successfully parsed!")
                st.write(parsed)
            except Exception as e:
                st.error(f"Parsing failed: {e}")
        else:
            try:
                fixing_parser = OutputFixingParser(base_parser, model)
                parsed = fixing_parser.parse(raw_input)
                st.success("Successfully parsed after auto-repair!")
                st.write(parsed)
            except Exception as e:
                st.error(f"Correction also failed: {e}")
