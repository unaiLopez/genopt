import numpy as np

from genopt.individual import Individual, random_choice


def _genes_are_equal(gene_1, gene_2) -> bool:
    try:
        return bool(gene_1 == gene_2)
    except (TypeError, ValueError):
        return False


class Mutation:
    __instance = None

    @staticmethod
    def getInstance(mutation_type: str, prob_mutation: float, search_space_type: str, params: dict):
        instance = Mutation.__instance
        if (instance is None or instance.mutation_type != mutation_type or instance.prob_mutation != prob_mutation
                or instance.search_space_type != search_space_type or instance.params is not params):
            Mutation(mutation_type, prob_mutation, search_space_type, params)
        return Mutation.__instance

    def __init__(self, mutation_type: str, prob_mutation: float, search_space_type: str, params: dict):
        Mutation.__instance = self
        self.mutation_type = mutation_type
        self.prob_mutation = prob_mutation
        self.search_space_type = search_space_type
        self.params = params

    @staticmethod
    def _mutate_to_a_different_value(child_genome, gene_index, values):
        # Picks uniformly among the values different from the current gene. If there is no different value
        # (single value search space) the gene is kept as it is instead of looping forever.
        candidates = [value for value in values if not _genes_are_equal(value, child_genome[gene_index])]
        if len(candidates) > 0:
            child_genome[gene_index] = random_choice(candidates)

        return child_genome

    def _mutate_fixed_binary_param(self, child_genome, gene_index, param):
        if not _genes_are_equal(self.params.get(param)[0], child_genome[gene_index]):
            child_genome[gene_index] = self.params.get(param)[0]
        else:
            child_genome[gene_index] = self.params.get(param)[1]

        return child_genome

    def _mutate_flexible_int_param(self, child_genome, gene_index, param):
        low = self.params[param]['low']
        high = self.params[param]['high']
        if low == 0 and high == 1:
            if child_genome[gene_index] == 0:
                child_genome[gene_index] = 1
            else:
                child_genome[gene_index] = 0
        elif low != high:
            keep_mutating = True
            while keep_mutating:
                new_gene = np.random.randint(low, high + 1)
                if new_gene != child_genome[gene_index]:
                    keep_mutating = False
            child_genome[gene_index] = new_gene

        return child_genome

    def _mutate_flexible_categorical_param(self, child_genome, gene_index, param):
        choices = self.params.get(param).get('choices')
        if len(choices) == 2:
            if choices[0] != child_genome[gene_index]:
                child_genome[gene_index] = choices[0]
            else:
                child_genome[gene_index] = choices[1]
        else:
            child_genome = self._mutate_to_a_different_value(child_genome, gene_index, choices)

        return child_genome

    def _mutate_fixed_non_binary_param(self, child_genome, gene_index, param):
        return self._mutate_to_a_different_value(child_genome, gene_index, self.params.get(param))

    def _fixed_search_mutation_process(self, child: Individual, gene_index: int, param: str) -> Individual:
        child_genome = child.genome
        if len(self.params.get(param)) == 2:
            child_genome = self._mutate_fixed_binary_param(child_genome, gene_index, param)
        else:
            child_genome = self._mutate_fixed_non_binary_param(child_genome, gene_index, param)
        child.genome = child_genome

        return child

    def _flexible_search_mutation_process(self, child: Individual, gene_index: int, param: str) -> Individual:
        child_genome = child.genome
        if self.params.get(param).get('type') == 'int':
            child_genome = self._mutate_flexible_int_param(child_genome, gene_index, param)
        elif self.params.get(param).get('type') == 'float':
            child_genome[gene_index] = np.random.uniform(self.params[param]['low'], self.params[param]['high'])
        elif self.params.get(param).get('type') == 'categorical':
            child_genome = self._mutate_flexible_categorical_param(child_genome, gene_index, param)
        else:
            raise ValueError(f'Type {self.params.get(param).get("type")} not supported.')
        child.genome = child_genome

        return child

    def _get_gene_indexes_to_mutate(self, child: Individual) -> np.ndarray:
        # Between 1 and len(child) - 1 distinct genes (at least 1 gene for single gene individuals).
        # Distinct genes avoid mutating twice the same gene, which would undo binary mutations.
        number_of_mutations = np.random.randint(1, max(2, len(child)))
        return np.random.choice(len(child), size=number_of_mutations, replace=False)

    def _single_mutation_in_fixed_search(self, child: Individual) -> Individual:
        gene_index = np.random.randint(0, len(child))
        param = list(self.params.keys())[gene_index]
        child = self._fixed_search_mutation_process(child, gene_index, param)

        return child

    def _single_mutation_in_flexible_search(self, child: Individual) -> Individual:
        gene_index = np.random.randint(0, len(child))
        param = list(self.params.keys())[gene_index]
        child = self._flexible_search_mutation_process(child, gene_index, param)

        return child

    def _multiple_mutation_in_fixed_search(self, child: Individual) -> Individual:
        param_names = list(self.params.keys())
        for gene_index in self._get_gene_indexes_to_mutate(child):
            child = self._fixed_search_mutation_process(child, gene_index, param_names[gene_index])

        return child

    def _multiple_mutation_in_flexible_search(self, child: Individual) -> Individual:
        param_names = list(self.params.keys())
        for gene_index in self._get_gene_indexes_to_mutate(child):
            child = self._flexible_search_mutation_process(child, gene_index, param_names[gene_index])

        return child

    def mutate(self, child: Individual) -> Individual:
        if self.mutation_type not in ('single-gene', 'multiple-genes'):
            raise Exception(f'Mutation type {self.mutation_type} not supported.')
        if np.random.rand() < self.prob_mutation:
            if self.mutation_type == 'single-gene':
                if self.search_space_type == 'fixed_search':
                    return self._single_mutation_in_fixed_search(child)
                else:
                    return self._single_mutation_in_flexible_search(child)
            else:
                if self.search_space_type == 'fixed_search':
                    return self._multiple_mutation_in_fixed_search(child)
                else:
                    return self._multiple_mutation_in_flexible_search(child)
        else:
            return child
