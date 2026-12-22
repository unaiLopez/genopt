import numbers

from typing import List, Union

MAX_EXACT_INT = 2 ** 53  # Genes are stored as float64.


class Parameters:
    """Builders of the flexible search space params."""

    @staticmethod
    def suggest_categorical(choices: List[str]) -> dict:
        if len(choices) == 0 or not all(isinstance(choice, str) for choice in choices):
            raise ValueError('Choices must be a non empty list of strings.')
        return {'type': 'categorical', 'choices': choices}

    @staticmethod
    def suggest_int(low: int, high: int, log: bool = False) -> dict:
        return _numeric_range('int', low, high, log)

    @staticmethod
    def suggest_float(low: float, high: float, log: bool = False) -> dict:
        return _numeric_range('float', low, high, log)


def _numeric_range(param_type: str, low: Union[int, float], high: Union[int, float], log: bool) -> dict:
    if param_type == 'int':
        number_type = numbers.Integral
        kind = 'an integer'
        convert = int
    else:
        number_type = numbers.Real
        kind = 'a number'
        convert = float
    for name, value in [('Low', low), ('High', high)]:
        if isinstance(value, bool) or not isinstance(value, number_type):
            raise ValueError(f'{name} must be {kind}. Got {value!r}.')
    low = convert(low)
    high = convert(high)
    if param_type == 'int' and max(abs(low), abs(high)) > MAX_EXACT_INT:
        raise ValueError('Int bounds must be within ±2**53, the integers float64 holds exactly. '
                         f'Got {low} and {high}.')
    if low > high:
        raise ValueError('Low must be lower than or equal to high.')
    if log and low <= 0:
        raise ValueError('Low must be greater than 0 for a log scale.')
    return {'type': param_type, 'low': low, 'high': high, 'log': log}
