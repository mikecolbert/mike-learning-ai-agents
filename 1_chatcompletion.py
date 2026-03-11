from groq import Groq

client = Groq()
completion = client.chat.completions.create(
    model="qwen/qwen3-32b",
    messages=[
      {
        "role": "system",
        "content": "You are an agent that helps Python devs learn new mathy concepts with Python. Instead of using LaTeX, always use Python, even if the code wouldn't really run, so that users who are better at code than math have an example that works for them."
      },
      {
        "role": "user",
        "content": "Please explain the ideas from Principia Mathematica."
      }
    ],
    temperature=0.6,
    max_completion_tokens=4096,
    top_p=0.95,
    reasoning_effort="default",
    stream=False,
    stop=None
)

print(completion.choices[0].message)

# for chunk in completion:
#     print(chunk.choices[0].delta.content or "", end="")
