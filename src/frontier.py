"""The hand-picked list of "frontier" models compared in the README.

Edit FRONTIER to change what is compared. Each entry is an OpenRouter model id
exactly as it appears in data/prices.csv, plus a short note on why it is there.
Open-weight or closed is not set here: it comes from the snapshot data, using
the same Hugging Face id heuristic as everywhere else in the project.

How these were picked (19 November 2026): for each lab, the model its own
OpenRouter description calls the flagship or most capable, or the newest model
in its top tier, taken from the snapshot data. Only models that were in the
snapshot were considered. This is a judgement call, not a benchmark result.
"""

FRONTIER = [
    ("openai/gpt-6.2-astra", "OpenAI's top model; the ~openai/gpt-astra-latest alias points here"),
    ("anthropic/claude-fable-5.2", "described as Anthropic's most capable model"),
    ("google/gemini-4-carbon", "the Gemini 4 'pro' model; the ~google/gemini-pro-latest alias points here"),
    ("x-ai/grok-4.7", "described as the flagship; the ~x-ai/grok-latest alias points here"),
    ("meta/muse-wonder", "described as Meta's frontier reasoning model"),
    ("meta/muse-spark-open", "Meta's open-weight model, tuned for coding"),
    ("qwen/qwen4-max", "described as the flagship of Alibaba's Qwen4 series"),
    ("qwen/qwen3.8-2.4t-a95b", "open-weight version of Qwen3.8 Max"),
    ("deepseek/deepseek-v4-pro-0813", "DeepSeek's V4 Pro; the ~deepseek/deepseek-pro-latest alias points here"),
    ("moonshotai/kimi-k3.1-pro", "described as Moonshot AI's flagship open-weight model"),
    ("mistralai/mistral-large-4-0", "described as Mistral's frontier model"),
    ("z-ai/glm-5.3", "Z.ai's GLM-5.3; the ~z-ai/glm-latest alias points here"),
]

FRONTIER_IDS = [model_id for model_id, _ in FRONTIER]
