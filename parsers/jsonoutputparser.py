from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "deepseek-ai/DeepSeek-R1",task = "text-generation")

model = ChatHuggingFace(llm = llm)

# 1 prompt is to get detailed report
# 2 prompt to get summary

parser = JsonOutputParser()

template1 = PromptTemplate(
    template="Give me the name , age and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

# prompt1= template1.format()
# result = model.invoke(prompt1)

# # print(result)
# final_result = parser.parse(result.content)
chain = template1 | model | parser
# Need to send blank dictionary even if there is no input variables 
final_result = chain.invoke({})
print(final_result)