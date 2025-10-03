

dataset:list[dict[str, str]] = [
    {"question":"What is the caital of France", "reference":"Paris"},
    {"question":"What is 2+2", "reference":"4"}
]


def keyword_presence_check(model_output: str, keywords: list[str]) -> bool:
    """Checks if ALL required keywords are present in the output."""
    output_lower = model_output.lower()
    return all(keyword.lower() in output_lower for keyword in keywords)


import day_15.util.util  as util
llm = util.getOpenLLM()

for dataItem in dataset:
    result = llm.invoke(dataItem["question"]).content
    dataItem["answer"]=result
    dataItem["hallunication"] = not keyword_presence_check(result,[dataItem["reference"]])
print(dataset)