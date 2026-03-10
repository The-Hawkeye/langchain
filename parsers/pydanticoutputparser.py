from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "deepseek-ai/DeepSeek-R1",task = "text-generation")

model = ChatHuggingFace(llm = llm)

class Pesron(BaseModel):
    name : str = Field(description="Name of the person")
    age : int = Field(description="age of the person", gt=18, lt=100)
    city: str = Field(description="Name of the city where the person was born")

parser= PydanticOutputParser(pydantic_object=Pesron)

template  = PromptTemplate(
    template="Generate the name , age and city of a fictional {place} person \n {format_instruction}",
    input_variables=['place'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

# prompt = template.invoke({'place': "australian"})

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)

chain = template | model | parser

final_result = chain.invoke({'place': 'uae'})

print(final_result)