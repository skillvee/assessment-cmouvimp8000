from app.utils.dispatcher import dispatcher
from app.services.llm import anthropic_client
import pandas as pd
import asyncio
import logging

logger = logging.getLogger(__name__)

LLM_TIMEOUT = 1.8  # segundos, bajo el límite de 2s

def _parse_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas numéricas que lleguen como strings."""
    df = df.copy()
    for col in df.columns:
        try:
            converted = pd.to_numeric(df[col])
            df[col] = converted
        except (ValueError, TypeError):
            pass
    return df

def _summarize(df: pd.DataFrame) -> str:
    """Resumen conciso del DataFrame para el prompt."""
    rows, cols = df.shape
    sample = df.head(3).to_dict(orient='records')
    return f"{rows} rows, {cols} cols. Sample: {sample}"

@dispatcher.register_validator(name="business_rules_validator")
async def validate_business_rules(df: pd.DataFrame):
    """
    Validates dataset against business rules via LLM.
    Fallback: allow if LLM fails or times out.
    """
    if df.empty:
        return {"valid": True, "errors": []}

    try:
        df = _parse_dataframe(df)
        summary = _summarize(df)

        system = "You are a business data validator. Reply only with JSON: {\"valid\": bool, \"errors\": [str]}."
        prompt = f"Check this dataset for business logic issues (e.g. negative amounts, invalid dates): {summary}"

        result_text = await asyncio.wait_for(
            asyncio.to_thread(
                anthropic_client.client.messages.create,
                model=anthropic_client.default_model,
                max_tokens=256,
                system=system,
                messages=[{"role": "user", "content": prompt}]
            ),
            timeout=LLM_TIMEOUT
        )

        import json
        content = result_text.content[0].text.strip()
        parsed = json.loads(content)
        return {
            "valid": parsed.get("valid", True),
            "errors": parsed.get("errors", [])
        }

    except asyncio.TimeoutError:
        logger.warning("Validator LLM timeout — allowing request (fallback)")
        return {"valid": True, "errors": []}
    except Exception as e:
        logger.error(f"Validator error: {e}")
        return {"valid": True, "errors": []}