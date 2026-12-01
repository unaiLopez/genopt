from typing import List, Union


class Parameters:
    """Builders of the flexible search space params."""

    @staticmethod
    def suggest_categorical(choices: List[str]) -> dict:
        if len(choices) == 0 or not all(isinstance(choice, str) for choice in choices):
            raise ValueError('Choices must be a non empty list of strings.')
        return {'type': 'categorical', 'choices': choices}

    @staticmethod
    def suggest_int(low: int, high: int) -> dict:
        return _numeric_range('int', low, high)

    @staticmethod
    def suggest_float(low: float, high: float) -> dict:
        return _numeric_range('float', low, high)


def _numeric_range(param_type: str, low: Union[int, float], high: Union[int, float]) -> dict:
    for name, value in [('Low', low), ('High', high)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{name} must be a number.')
    if low > high:
        raise ValueError('Low must be lower than or equal to high.')
    return {'type': param_type, 'low': low, 'high': high}
