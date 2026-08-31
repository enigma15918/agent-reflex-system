import streamlit as st

from typing import TypedDict
from langgraph.graph import StateGraph,END
from langchain_openai import ChatOpenAI

# start of streamlit page

st.set_page_config(page_title="QA chatbot",page_icon="")



st.title("This is QA chat bot of the project you can ask him as you want")

responses=[]
ai_responses=[]
st.session_state["qs"]=st.chat_input("enter your question")
question_user=st.session_state["qs"]
responses.append(question_user)

# Define Scheme (State through graph)
class QAstate(TypedDict):
    question: str|None
    context:str|None
    answer:str|None

trail_state=QAstate(
    question="what is the main purpose of that QA chatbot",
    answer=None
)

# print(trail_state["answer"])

# function of first node
def input_validation_node(state):

    question=state.get("question","").strip()

    if not question:
        return {"valid":False,"error":"Question is empty please fill it"}

    return {"valid":True}
trail_state["question"]=""
# print(input_validation_node(trail_state))

# function of second node

def context_provider_node(state):
    question=state.get("question","").lower()

    if "langgraph" in question or "guided project" in question:

        context="""
    tell him anything about langchain and langgraph, agentic system

"""
        return {"context":context}

    return {"context":None}

llm=ChatOpenAI(
    api_key="",
    model="qwen/qwen3.8-flash",
    base_url="https://ai.hackclub.com/proxy/v1"
)

def llm_qa_node(state):
    question=state.get("question","")
    context=state.get("context","")

    if not context:
        answer="Please either your question out of my context or you did not write 'langgraph' or 'guided project'"
        ai_responses.append(answer)
        return {"answer": answer}

    prompt=f"Context: {context} \n Question:{question}\n answer question based on the context"

    try:
        response=llm.invoke(prompt)
        answer=response.content.strip()
        ai_responses.append(answer)
        return{"answer":answer}
    except Exception as e:
        return{"answer":f"some error from the sever ,\n {e}"}

qa_workflow=StateGraph(QAstate)

qa_workflow.add_node("InputNode",input_validation_node)

qa_workflow.add_node("ContextNode",context_provider_node)

qa_workflow.add_node("QANode",llm_qa_node)

qa_workflow.set_entry_point("InputNode")

qa_workflow.add_edge("InputNode","ContextNode")

qa_workflow.add_edge("ContextNode","QANode")

qa_workflow.add_edge("QANode",END)

qa_app=qa_workflow.compile()
if question_user:
    if question_user.strip=="":
        st.info("Please no empty input")
    else:
        with st.spinner("please wait .... "):
            ai_response=qa_app.invoke({"question":question_user})

    for i in range(len(ai_responses)):
        with st.chat_message("human"):
            st.write(responses[i])
        with st.chat_message("ai"):
            st.write(ai_responses[i])
