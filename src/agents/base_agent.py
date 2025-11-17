from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.tools import Tool
from src.core.llm import LLMManager
from src.core.database import sessionLocal, ConversationHistory, DatabaseManager
from src.utils.config import settings
import logging

logger = logging.getLogger(__name__)

REACT_PROMPT = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""


class BaseAgent(ABC):
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.llm_manager = LLMManager()
        self.llm = self.llm_manager.get_llm()
        self.tools = []
        self.agent = None
        self.agent_executor = None
        self.db_manager = DatabaseManager()
        self._setup_agent()

    @abstractmethod
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the agent"""
        pass

    @abstractmethod
    def _setup_tools(self) -> List[Tool]:
        """Setup tools for the agent"""
        pass

    def _setup_agent(self):
        """Setup the agent with tools and prompt"""
        self.tools = self._setup_tools()

        # Create prompt with required variables
        prompt = PromptTemplate(
            template=REACT_PROMPT,
            input_variables=["input", "tools", "tool_names", "agent_scratchpad"]
        )

        # Create ReAct agent
        self.agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )

        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            max_iterations=settings.max_iterations,
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )

    def run(self, input_text: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Run the agent with input"""
        try:
            # For now, we'll skip chat history with ReAct agent
            # as it requires a different approach

            result = self.agent_executor.invoke({
                "input": input_text
            })

            # Store conversation
            if session_id:
                self.db_manager.store_conversation(
                    session_id=session_id,
                    user_input=input_text,
                    agent_response=result["output"],
                    agent_type=self.name,
                    extra_data={
                        "tools_used": [tool.name for tool in self.tools],
                        "intermediate_steps": len(result.get("intermediate_steps", []))
                    }
                )

            return {
                "success": True,
                "output": result["output"],
                "agent": self.name,
                "intermediate_steps": result.get("intermediate_steps", [])
            }

        except Exception as e:
            logger.error(f"Agent {self.name} failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "agent": self.name
            }

    def _get_conversation_history(self, session_id: str) -> List:
        """Get conversation history from database"""
        db = sessionLocal()
        try:
            history = db.query(ConversationHistory).filter_by(
                session_id=session_id
            ).order_by(ConversationHistory.created_at).all()

            messages = []
            for h in history:
                messages.append(HumanMessage(content=h.user_input))
                messages.append(AIMessage(content=h.agent_response))

            return messages[-10:]  # Return last 10 messages
        finally:
            db.close()


    def _store_conversation(self, session_id: str, user_input: str, agent_response: str):
        """Store conversation in database"""
        db = sessionLocal()
        try:
            conversation = ConversationHistory(
                session_id=session_id,
                user_input=user_input,
                agent_response=agent_response,
                agent_type=self.name
            )
            db.add(conversation)
            db.commit()
        finally:
            db.close()