from scripts.check_requirements_spec import check_requirements


def test_requirements_spec_contract_passes():
    assert check_requirements() == []
