from typing import Dict, Any, List, Optional
from enum import Enum
from src.agents.research_agent import ResearchAgent
from src.agents.qa_agent import QAAgent
from src.agents.summary_agent import SummaryAgent
from src.core.llm import LLMManager
import logging
import json

logger = logging.getLogger(__name__)


class AgentType(Enum):
    RESEARCH = "research"
    QA = "qa"
    SUMMARY = "summary"


class Orchestrator:
    def __init__(self):
        self.llm_manager = LLMManager()
        self.llm = self.llm_manager.get_llm()
        self.agents = {
            AgentType.RESEARCH: ResearchAgent(),
            AgentType.QA: QAAgent(),
            AgentType.SUMMARY: SummaryAgent()
        }

    def route_request(self, user_input: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Route user request to appropriate agent"""
        try:
            # Determine which agent to use
            agent_type = self._determine_agent(user_input)

            # Execute with selected agent
            agent = self.agents[agent_type]
            result = agent.run(user_input, session_id)

            return {
                "success": True,
                "agent_used": agent_type.value,
                "result": result
            }

        except Exception as e:
            logger.error(f"Orchestrator failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def multi_agent_task(self, task: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Execute a task using multiple agents"""
        try:
            # Analyze the task
            task_plan = self._create_task_plan(task)

            results = {}
            for step in task_plan["steps"]:
                agent_type = AgentType[step["agent"].upper()]
                agent = self.agents[agent_type]

                # Use previous results in the query if needed
                query = step["query"]
                if step.get("use_previous_results") and results:
                    query += f"\n\nPrevious findings: {json.dumps(results, indent=2)}"

                result = agent.run(query, session_id)
                results[step["name"]] = result

            return {
                "success": True,
                "task_plan": task_plan,
                "results": results
            }

        except Exception as e:
            logger.error(f"Multi-agent task failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def _determine_agent(self, user_input: str) -> AgentType:
        """Determine which agent to use based on user input"""
        prompt = f"""Analyze the following user request and determine which agent type would be most appropriate:

        User request: {user_input}

        Available agents:
        - research: For finding and retrieving information from documents
        - qa: For answering specific questions based on documents
        - summary: For creating summaries of documents or topics

        Respond with only the agent type name (research, qa, or summary)."""

        response = self.llm.invoke(prompt).strip().lower()

        # Map response to AgentType
        if "research" in response:
            return AgentType.RESEARCH
        elif "summary" in response:
            return AgentType.SUMMARY
        else:
            return AgentType.QA  # Default to QA

    def _create_task_plan(self, task: str) -> Dict[str, Any]:
        """Create a plan for multi-agent task execution"""
        prompt = f"""Create a step-by-step plan for completing the following task using multiple agents:

        Task: {task}

        Available agents:
        - research: For finding and retrieving information from documents
        - qa: For answering specific questions based on documents
        - summary: For creating summaries of documents or topics

        Provide the plan as a JSON object with the following structure:
        {{
            "task": "task description",
            "steps": [
                {{
                    "name": "step name",
                    "agent": "agent type",
                    "query": "specific query for the agent",
                    "use_previous_results": true/false
                }}
            ]
        }}"""

        response = self.llm.invoke(prompt)

        # Parse JSON from response
        try:
            # Extract JSON from the response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                # Fallback plan
                return {
                    "task": task,
                    "steps": [
                        {
                            "name": "research",
                            "agent": "research",
                            "query": task,
                            "use_previous_results": False
                        },
                        {
                            "name": "answer",
                            "agent": "qa",
                            "query": task,
                            "use_previous_results": True
                        }
                    ]
                }
        except:
            # Fallback plan
            return {
                "task": task,
                "steps": [
                    {
                        "name": "research",
                        "agent": "research",
                        "query": task,
                        "use_previous_results": False
                    }
                ]
            }