from typing import Dict, Any
from app.agents.query_agent import QueryAgent
from app.utils.logger import logger
from app.utils.dispatcher import dispatcher

class Orchestrator:
    def __init__(self):
        self.query_agent = QueryAgent()

    async def process_request(self, user_query: str) -> Dict[str, Any]:
        logger.info(f"Processing user query: {user_query}")
        
        # 1. Generate and execute SQL
        query_result = await self.query_agent.execute(user_query)
        
        if not query_result.get("success"):
            return {"error": "Failed to generate valid results"}

        dataset = query_result.get("data")

        validation_results = await dispatcher.run_validators(dataset)
        validation_passed = all(r["passed"] for r in validation_results)
        validation_errors = [e for r in validation_results for e in r["errors"]]

        status = "success" if validation_passed else "partial"

        return {
            "status": status,
            "data": dataset,
            "metadata": query_result.get("metadata"),
            "validation": {
                "passed": validation_passed,
                "results": validation_results,
                "errors": validation_errors
        }
    }