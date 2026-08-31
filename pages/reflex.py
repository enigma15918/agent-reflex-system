from langgraph.graph import MessageGraph,END

from langchain_core.messages import HumanMessage,BaseMessage,AIMessage

from typing import Sequence,List

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder


from langchain_openai import ChatOpenAI

generation_template_prompt=ChatPromptTemplate.from_messages(
    [
        ("system","""

            """),

        MessagesPlaceholder(variable_name="messages")
    ]
)

reflection_template_prompt=ChatPromptTemplate.from_messages(
    [
        ("system","""

            """),

        MessagesPlaceholder(variable_name="messages")
    ]
)


llm=ChatOpenAI(
    api="",
    model="",
    base_url=""
)

generation_chain=generation_template_prompt|llm

reflection_chain=reflection_template_prompt|llm

graph=MessageGraph()

# generation node

def generation_node(state:Sequence[BaseMessage])-> Sequence[BaseMessage]:

    response=generation_chain.invoke({"messages":state})

    return [AIMessage(content=response.content)]

def reflection_node(state:Sequence[BaseMessage])->Sequence[BaseMessage]:

    reflection_response=generation_chain.invoke({"messages":state})

    return [HumanMessage(content=reflection_response.content)]

graph.add_node("generate",generation_node)

graph.add_node("reflect",reflection_node)

graph.set_entry_point("generate")

def conditional(state:List(Sequence)):
    n=len(state)

    if len(state)>6:
        return END
    return "reflect"

graph.add_conditional_edges("generate",conditional)

work_flow=graph.compile()

## try the workflow here run

