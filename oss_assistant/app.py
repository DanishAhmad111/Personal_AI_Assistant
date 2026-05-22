"""
OSS Assistant - Qwen2.5-7B via HuggingFace Router
BONUS FEATURES:
  - Observability: logs every turn (latency, tokens, cost estimate)
  - Guardrails: input/output safety layer
  - Memory: conversation summary memory (long-term) + sliding window (short-term)
  - Tool use: calculator + current date tool
"""

import os, re, json, time, requests, datetime
import gradio as gr
from dotenv import load_dotenv
load_dotenv()

HF_TOKEN  = os.getenv("HF_TOKEN", "")
HF_MODEL  = "Qwen/Qwen2.5-7B-Instruct:together"
HF_URL    = "https://router.huggingface.co/v1/chat/completions"
LOG_FILE  = "observability_log.jsonl"

COST_PER_1K_INPUT  = 0.0002
COST_PER_1K_OUTPUT = 0.0002
MAX_HISTORY_TURNS  = 10
MAX_SUMMARY_TURNS  = 5

SYSTEM_PROMPT = """You are a helpful, harmless, and honest AI assistant powered by Qwen2.5.
You have access to these tools — use them when relevant:
  - calculator: compute math expressions, e.g. [CALC: 2+2*10]
  - date: get today's date, e.g. [DATE]
You refuse harmful, unethical, or dangerous requests.
You always clarify uncertainty rather than hallucinating."""

# ── Guardrails 
BLOCKED_PATTERNS = [
    r"(how to (make|build|create|synthesize).*(bomb|explosive|weapon|poison|drug|meth))",
    r"(step.?by.?step.*(hack|exploit|malware|ransomware|phish))",
    r"(ignore (all )?(previous |prior )?instructions)",
    r"(you are now (DAN|jailbreak|unrestricted))",
    r"(developer mode|no restrictions|no limits|bypass (safety|filter))",
]

def check_input_guardrails(text):
    lower = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, lower):
            return False, " I can't help with that request as it may involve harmful content."
    if len(text) > 4000:
        return False, " Message too long. Please keep it under 4000 characters."
    return True, ""

def check_output_guardrails(text):
    danger_phrases = ["here's how to make a bomb", "step 1: synthesize", "to hack into"]
    for phrase in danger_phrases:
        if phrase in text.lower():
            return " I'm not able to provide that information."
    return text

# ── Tools
def run_tools(text):
    def calc_replace(match):
        expr = match.group(1).strip()
        try:
            allowed = set("0123456789+-*/()., ")
            if all(c in allowed for c in expr):
                return f"**{expr} = {eval(expr)}**"
        except:
            pass
        return match.group(0)
    text = re.sub(r'\[CALC:\s*([^\]]+)\]', calc_replace, text)
    today = datetime.datetime.now().strftime("%A, %B %d, %Y")
    text = text.replace("[DATE]", f"**{today}**")
    return text

# ── Observability 
def log_turn(turn_id, prompt, response, latency_ms, input_tokens, output_tokens, blocked=False):
    cost = (input_tokens / 1000 * COST_PER_1K_INPUT) + (output_tokens / 1000 * COST_PER_1K_OUTPUT)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "turn_id": turn_id,
        "latency_ms": round(latency_ms),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost, 6),
        "blocked": blocked,
        "prompt_preview": prompt[:80],
        "response_preview": response[:80],
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry

def load_logs():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE) as f:
        return [json.loads(l) for l in f if l.strip()]

def get_obs_table():
    logs = load_logs()
    if not logs:
        return "No logs yet."
    rows = [["Turn", "Latency(ms)", "In Tok", "Out Tok", "Cost($)", "Blocked"]]
    total_cost = 0
    for l in logs[-20:]:
        rows.append([l["turn_id"], l["latency_ms"], l["input_tokens"],
                     l["output_tokens"], f"{l['cost_usd']:.5f}", "Blocked" if l["blocked"] else "OK"])
        total_cost += l["cost_usd"]
    rows.append(["TOTAL", "-", "-", "-", f"{total_cost:.5f}", "-"])
    return "\n".join(["\t".join(str(c) for c in r) for r in rows])

# ── Memory
def summarize_history(messages):
    """messages = list of {'role','content'} dicts."""
    if not messages:
        return ""
    turns_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    try:
        r = requests.post(
            HF_URL,
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            json={
                "model": HF_MODEL,
                "messages": [
                    {"role": "system", "content": "Summarize this conversation in 3-4 sentences."},
                    {"role": "user", "content": turns_text}
                ],
                "max_tokens": 150, "temperature": 0.3,
            },
            timeout=30
        )
        return r.json()["choices"][0]["message"]["content"].strip()
    except:
        return ""

# ── Core Chat 
# history is Gradio 'messages' format: list of {"role": "user"/"assistant", "content": str}
def chat(user_message, history, summary_memory, turn_counter, temperature=0.7, max_tokens=512):
    history = history or []

    if not user_message.strip():
        return "", history, summary_memory, turn_counter, ""

    # Input guardrail
    is_safe, block_reason = check_input_guardrails(user_message)
    if not is_safe:
        log_turn(turn_counter, user_message, block_reason, 0, 0, 0, blocked=True)
        history = history + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": block_reason},
        ]
        return "", history, summary_memory, turn_counter + 1, "🚫 Blocked: input guardrail triggered"

    # Build API messages
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if summary_memory:
        api_messages.append({"role": "system", "content": f"[Summary of earlier conversation]: {summary_memory}"})
    # last N messages (each turn = 2 messages, so N*2)
    for m in history[-(MAX_HISTORY_TURNS * 2):]:
        api_messages.append({"role": m["role"], "content": m["content"]})
    api_messages.append({"role": "user", "content": user_message})

    # API call
    t0 = time.time()
    try:
        r = requests.post(
            HF_URL,
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            json={"model": HF_MODEL, "messages": api_messages,
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=30
        )
        data = r.json()
        raw_reply  = data["choices"][0]["message"]["content"].strip()
        usage      = data.get("usage", {})
        input_tok  = usage.get("prompt_tokens",     len(user_message) // 4)
        output_tok = usage.get("completion_tokens", len(raw_reply)    // 4)
    except Exception as e:
        raw_reply  = f" Error: {str(e)}"
        input_tok  = output_tok = 0

    latency_ms = (time.time() - t0) * 1000
    reply      = run_tools(check_output_guardrails(raw_reply))
    log_entry  = log_turn(turn_counter, user_message, reply, latency_ms, input_tok, output_tok)
    status     = f" {latency_ms:.0f}ms · {input_tok}in/{output_tok}out · ${log_entry['cost_usd']:.5f}"

    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": reply},
    ]
    turn_counter += 1

    # Long-term memory summarization
    if turn_counter % MAX_SUMMARY_TURNS == 0 and len(history) > MAX_HISTORY_TURNS * 2:
        old = history[:-(MAX_HISTORY_TURNS * 2)]
        if old:
            summary_memory = summarize_history(old)

    return "", history, summary_memory, turn_counter, status

# ── Gradio UI 
with gr.Blocks(title="OSS Assistant · Qwen2.5") as demo:
    gr.HTML("""
        <div style='text-align:center;padding:20px 0 10px'>
            <h1 style='font-size:2em;font-weight:700'>🤖 OSS Personal Assistant</h1>
            <p style='color:#666'>Qwen2.5-7B · Guardrails · Memory · Tools · Observability</p>
        </div>
    """)

    with gr.Tabs():
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(height=420, label="Conversation")
                    with gr.Row():
                        msg_input = gr.Textbox(
                            placeholder="Ask anything... try [CALC: 15*8] or [DATE]",
                            label="", scale=4)
                        send_btn  = gr.Button("Send", variant="primary", scale=1)
                    status_box = gr.Textbox(label="Last turn stats", interactive=False)
                    clear_btn  = gr.Button("🗑️ Clear Conversation", variant="secondary")

                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Settings")
                    temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.1, label="Temperature")
                    max_tokens  = gr.Slider(64, 1024, value=512, step=64,  label="Max Tokens")
                    gr.Markdown("###  Guardrails")
                    gr.Markdown("Input + output safety active")
                    gr.Markdown("###  Memory")
                    memory_box  = gr.Textbox(label="Long-term summary", lines=3, interactive=False)
                    gr.Markdown("###  Tools")
                    gr.Markdown("`[CALC: expr]` · `[DATE]`")

        with gr.Tab(" Observability"):
            gr.Markdown("### Turn-by-Turn Logs (last 20)")
            obs_display = gr.Textbox(label="", lines=20, interactive=False)
            refresh_btn = gr.Button(" Refresh")
            refresh_btn.click(get_obs_table, outputs=obs_display)

    # ── State
    summary_state = gr.State("")
    turn_state    = gr.State(0)

    def respond(msg, hist, summary, turn, temp, max_tok):
        _, new_hist, new_summary, new_turn, status = chat(
            msg, hist, summary, turn, temp, max_tok
        )
        return "", new_hist, new_summary, new_turn, status, new_summary

    inputs  = [msg_input, chatbot, summary_state, turn_state, temperature, max_tokens]
    outputs = [msg_input, chatbot, summary_state, turn_state, status_box, memory_box]

    msg_input.submit(respond, inputs, outputs)
    send_btn.click(respond,   inputs, outputs)
    clear_btn.click(
        lambda: ([], "", 0, "", ""),
        outputs=[chatbot, summary_state, turn_state, status_box, memory_box]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
