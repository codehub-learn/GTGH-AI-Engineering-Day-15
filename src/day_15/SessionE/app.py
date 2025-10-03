import azure.functions as func
import logging
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)

# Initialize LLM (use Azure OpenAI deployment if available)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

@app.function_name(name="LawAssistant")
@app.route(route="lawassistant")  # e.g. GET /api/lawassistant
@app.cosmos_db_input(
    arg_name="lawDoc",
    database_name="LegalDB",
    container_name="Laws",
    connection="CosmosDBConnection",
    id="{lawId}",
    partition_key="{category}"
)
@app.cosmos_db_output(
    arg_name="outputDoc",
    database_name="LegalDB",
    container_name="LawQueries",
    connection="CosmosDBConnection"
)
def law_assistant(req: func.HttpRequest, lawDoc: func.DocumentList, outputDoc: func.Out[func.Document]) -> func.HttpResponse:
    logging.info("Processing LawAssistant request...")

    # Get query params
    law_id = req.params.get("lawId")
    category = req.params.get("category")
    user_question = req.params.get("question", "What does this law say?")

    if not lawDoc or len(lawDoc) == 0:
        return func.HttpResponse(
            f"Law with id={law_id}, category={category} not found.",
            status_code=404
        )

    # Extract the law text
    law_text = lawDoc[0].get("text", "No text available.")

    # Build prompt
    prompt_template = PromptTemplate(
        input_variables=["law", "question"],
        template=(
            "You are a legal assistant. Given the following law text:\n\n{law}\n\n"
            "Answer the user question clearly and concisely:\n\n{question}"
        )
    )
    prompt = prompt_template.format(law=law_text, question=user_question)

    # Ask the LLM
    response = llm.invoke(prompt)
    answer = response.content

    # Save the interaction into Cosmos DB (LawQueries container)
    log_entry = {
        "id": f"{law_id}-{category}",
        "lawId": law_id,
        "category": category,
        "question": user_question,
        "answer": answer
    }
    outputDoc.set(func.Document.from_dict(log_entry))

    # Return answer to user
    return func.HttpResponse(
        answer,
        status_code=200,
        mimetype="application/json"
    )
