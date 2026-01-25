from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "deepseek-ai/DeepSeek-R1", task = "text-generation")

model = ChatHuggingFace(llm = llm)

st.header("Research Tool")

paper_input = st.selectbox("Select reserach paper name", ["Attention is All you need", "GPT-3: Language models are few shot learners"])

style_input = st.selectbox("Select the style", ["Beginner-friendly", "Technical", "Mathematical"])

length_input = st.selectbox("Select length", ["Short (1-2 paragraphs)", "Meduim (3-5 paragraph)", "Long (detailed)"])

template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:

Explanation Style: {style_input}
Explanation Length: {length_input}

Mathematical Details:

Include relevant mathematical equations if present in the paper.

Explain the mathematical concepts using simple, intuitive code snippets where applicable.

Analogies:

Use relatable analogies to simplify complex ideas.

If certain information is not available in the paper, respond with:
"Insufficient information available" instead of guessing.

Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables=['paper_input','style_input','length_input'],
validate_template=True
)


# prompt = template.invoke({
#     'paper_input': paper_input,
#     'style_input': style_input,
#     'length_input': length_input
# })

if st.button("Summarize"):
    chain = template | model
    result = chain.invoke(
        {
    'paper_input': paper_input,
    'style_input': style_input,
    'length_input': length_input
}
    )
    # result = model.invoke(prompt)
    st.write(result.content)