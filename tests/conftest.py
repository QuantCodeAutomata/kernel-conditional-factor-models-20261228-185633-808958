"""Shared small fixtures; all data are simulated."""

import numpy as np
import pytest

from data.generate_synthetic import Panel, simulate_panel
from src.estimator import PanelBasis, evaluate_basis, panel_statistics
from src.kernels import ModelBasis, model_basis
from src.matrix_problem import PeriodStatistics


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of tests that load market data (none in this repository)."""
    config.addinivalue_line("markers", "market_data: test that loads market data from an API")


@pytest.fixture(scope="session")
def small_panel() -> Panel:
    """Model 2 with 40 periods and 60 assets."""
    return simulate_panel(2, 0.5, 60, 40, np.random.default_rng(1))


@pytest.fixture(scope="session")
def small_basis() -> ModelBasis:
    """Basis of model 2."""
    return model_basis(2, False)


@pytest.fixture(scope="session")
def small_values(small_panel: Panel, small_basis: ModelBasis) -> PanelBasis:
    """Basis functions at the characteristics of the small panel."""
    return evaluate_basis(small_basis, small_panel)


@pytest.fixture(scope="session")
def small_stats(small_panel: Panel, small_values: PanelBasis) -> PeriodStatistics:
    """Statistics a_t, B_t, c_t of the small panel."""
    return panel_statistics(small_values, small_panel.returns)
