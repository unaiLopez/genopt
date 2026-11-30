from typing import List


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Parameters:

    @staticmethod
    def suggest_categorical(choices: List[str]) -> dict:
        if len(choices) == 0:
            raise Exception(f'Choices must contain at least one value.')
        for choice in choices:
            if isinstance(choice, str) == False:
                raise Exception(f'Choices must be string.')
        return {'type': 'categorical', 'choices': choices}

    @staticmethod
    def suggest_int(low: int, high: int) -> dict:
        if not _is_number(low):
            raise Exception(f'Low must be a number.')
        elif not _is_number(high):
            raise Exception(f'High must be a number.')
        elif low > high:
            raise Exception(f'Low must be lower than or equal to high.')
        else:
            return {'type': 'int', 'low': low, 'high': high}

    @staticmethod
    def suggest_float(low: float, high: float) -> dict:
        if not _is_number(low):
            raise Exception(f'Low must be a number.')
        elif not _is_number(high):
            raise Exception(f'High must be a number.')
        elif low > high:
            raise Exception(f'Low must be lower than or equal to high.')
        else:
            return {'type': 'float', 'low': low, 'high': high}
