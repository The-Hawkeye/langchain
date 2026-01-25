from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, ChatMessage, HumanMessage


chat_template = ChatPromptTemplate(
    [
        ('system', 'You are a helpful {domain} expert'),
        ('human', 'Explain in simple terms , for given {topic}')
        # This is does not work same as PROMPTTEMPLATE
        # SystemMessage(content="You are a helpful {domain} expert"),
        # HumanMessage(content="Explain in simple terms , for given {topic}}")
     ]
)

prompt = chat_template.invoke({
    'domain': 'cricket',
    'topic': 'lbw'
})

print(prompt)