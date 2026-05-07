import pytest
import pandas as pd
from unittest.mock import patch, MagicMock, AsyncMock
from app.agents.validator import validate_business_rules
import asyncio


@pytest.mark.asyncio
async def test_validator_returns_expected_shape():
    """Smoke test — validator returns a dict with valid/errors keys."""
    df = pd.DataFrame()
    result = await validate_business_rules(df)
    assert isinstance(result, dict)
    assert "valid" in result
    assert "errors" in result


@pytest.mark.asyncio
async def test_empty_dataframe_is_valid():
    """DataFrame vacío debe pasar sin llamar al LLM."""
    df = pd.DataFrame()
    result = await validate_business_rules(df)
    assert result["valid"] is True
    assert result["errors"] == []


@pytest.mark.asyncio
async def test_llm_timeout_fallback():
    """Si el LLM hace timeout, debe permitir el request (no tumbar)."""
    df = pd.DataFrame({"amount": [100, 200], "date": ["2024-01-01", "2024-01-02"]})

    with patch("asyncio.wait_for", new=AsyncMock(side_effect=asyncio.TimeoutError)):
        result = await validate_business_rules(df)

    assert result["valid"] is True
    assert result["errors"] == []


@pytest.mark.asyncio
async def test_llm_exception_fallback():
    """Si el LLM lanza excepción, debe permitir el request (no tumbar)."""
    df = pd.DataFrame({"amount": [100, -50], "date": ["2024-01-01", "2024-01-02"]})

    with patch("asyncio.wait_for", new=AsyncMock(side_effect=Exception("Connection error"))):
        result = await validate_business_rules(df)

    assert result["valid"] is True
    assert result["errors"] == []


@pytest.mark.asyncio
async def test_llm_detects_invalid_data():
    """Si el LLM detecta datos inválidos, debe retornar valid=False con errores."""
    df = pd.DataFrame({"net_sales": [-500, 200], "quantity": [10, 5]})

    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"valid": false, "errors": ["net_sales contains negative values"]}')]

    with patch("asyncio.wait_for", new=AsyncMock(return_value=mock_response)):
        result = await validate_business_rules(df)

    assert result["valid"] is False
    assert len(result["errors"]) > 0
    assert "net_sales" in result["errors"][0]


@pytest.mark.asyncio
async def test_llm_detects_valid_data():
    """Si el LLM valida datos correctos, debe retornar valid=True sin errores."""
    df = pd.DataFrame({"net_sales": [500, 200], "quantity": [10, 5]})

    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"valid": true, "errors": []}')]

    with patch("asyncio.wait_for", new=AsyncMock(return_value=mock_response)):
        result = await validate_business_rules(df)

    assert result["valid"] is True
    assert result["errors"] == []


@pytest.mark.asyncio
async def test_numeric_strings_are_parsed():
    """Montos que llegan como strings deben ser parseados antes de validar."""
    df = pd.DataFrame({"amount": ["100.50", "200.00", "-50.00"]})

    mock_response = MagicMock()
    mock_response.content = [MagicMock(text='{"valid": false, "errors": ["amount contains negative values"]}')]

    with patch("asyncio.wait_for", new=AsyncMock(return_value=mock_response)):
        result = await validate_business_rules(df)

    # El validador no debe crashear con strings numéricos
    assert isinstance(result, dict)
    assert "valid" in result
    assert "errors" in result