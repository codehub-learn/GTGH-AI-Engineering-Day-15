
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from openai import AzureOpenAI, OpenAI
from dotenv import load_dotenv
import os
 
# Load environment variables from the .env file
load_dotenv()

def getLLM() -> AzureChatOpenAI:
    """Create a standard OpenAI Chat model instance."""
    return AzureChatOpenAI(
        azure_endpoint=  os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment= os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        model= os.getenv("AZURE_OPENAI_MODEL"),
        api_key = os.getenv("AZURE_OPENAI_API_KEY", "AKEY") ,
        temperature=0,
        max_tokens=200
    )


def getOpenLLM() -> ChatOpenAI:
    """Create a standard OpenAI Chat model instance."""
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),  # default to gpt-4o
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
        max_tokens=200
    )


def getOpenClient() -> OpenAI:
    """Create a standard OpenAI Chat model instance."""
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY")
    ) 



if __name__ == "__main__":
    llm = getLLM()