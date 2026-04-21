from groq import Groq
import os
import json

client = Groq()
completion = client.chat.completions.create(
    model="qwen/qwen3-32b",
    messages=[
      {
        "role": "system",
        "content": "Your role is as a documentation agent. Every time we produce code in this repository, your role will be to look at the Git working tree, and any files that are new, your job is to write a lesson that explains everything in the new code file that we've written. And then put the code file in a folder and name the folder with a unit and sequence it."
      }
    ],

    reasoning_effort="default",
     tools=[
      {
        "type":"function",
        "function":{
          "name":"list_dir",
          "description":"List the files and folders in a given directory",
          "parameters": {
            "type":"object","properties":{
              "dir_path":{
                "type":"string",
                "description":"The directory path"
                }
                }
                }
                }
                }
     ]
)

tool_call = json.loads(completion.choices[0].message.tool_calls[0].function.arguments)
print(tool_call)

def list_dir(directory_path: str) -> str:
  """list_dir:
  List the files and folders in a given directory
  Args:
  directory_path(str): The directory path
  Returns:
  str:  A list of files and folders in the directory
  """
  files_and_folders = os.listdir(directory_path)
  return "\n".join(files_and_folders)


print(list_dir(tool_call.get("dir_path")))

# for chunk in completion:
#     print(chunk.choices[0].delta.content or "", end="")
