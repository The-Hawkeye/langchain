from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional

load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "deepseek-ai/DeepSeek-R1", task = "text-generation")

model = ChatHuggingFace(llm = llm)

# Schema
class Review(TypedDict):
    # Annotated to overcome ambiguity
    summary: Annotated[str, 'A brief summary of the review']
    sentiment: str
    pros: Annotated[Optional[list[str]], 'List all the pros mention in the review']
    cons: Annotated[Optional[list[str]], 'List all the cons mention in the review']

structured_model = model.with_structured_output(Review)

# response = model.invoke("what is the capital of india")

response = structured_model.invoke("Not happy with the product  cons: especially the switch was not working correctly")
# print(response.content)
print(response['summary'])
print(response['sentiment'])
print(response['cons'])