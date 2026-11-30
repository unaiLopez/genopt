import numpy as np


class DataTypeInference:

    @staticmethod
    def infer_search_space_type(params: dict) -> str:
        if not isinstance(params, dict) or len(params) == 0:
            raise Exception('Params must be a non empty dictionary.')

        search_space_type = None
        for key, values in params.items():
            if not isinstance(key, (str, int)):
                raise Exception('Params keys must be string or int type.')

            if isinstance(values, dict):
                param_search_space_type = 'flexible_search'
            elif isinstance(values, (list, np.ndarray)):
                if len(values) == 0:
                    raise Exception(f'Param {key} must contain at least one value.')
                param_search_space_type = 'fixed_search'
            else:
                raise Exception('Unable to infer search space type. Please check your search space format.')

            if search_space_type is None:
                search_space_type = param_search_space_type
            elif search_space_type != param_search_space_type:
                raise Exception('Unable to infer search space type. Please check your search space format.')

        return search_space_type
