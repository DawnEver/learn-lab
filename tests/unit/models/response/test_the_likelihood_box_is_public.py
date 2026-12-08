"""The likelihood search box is public on the response package (D158 P1): consumers never reach the internal module."""

from learn_lab.models import response
from learn_lab.models.response import likelihood


def test_the_box_is_exported_by_the_package_and_defined_once() -> None:
    assert 'Box' in response.__all__
    assert response.Box is likelihood.Box
