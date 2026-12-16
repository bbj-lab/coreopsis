#!/usr/bin/env python3

"""
versions of Flower's strategies that save the model after each training round,
and have it evaluated only every so many rounds
"""

import flwr as fl
import transformers

from coreopsis.task import set_weights, unpack_context


class SaveModelMixin(fl.server.strategy.Strategy):
    """
    Mixin to save a copy of the model after each aggregation round;
    can be combined with any fl.server.strategy
    """

    def __init__(
        self,
        *args,
        net: transformers.PreTrainedModel,
        context: fl.common.Context,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.net = net
        self.context = context

    def aggregate_fit(self, server_round: int, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )

        set_weights(self.net, fl.common.parameters_to_ndarrays(aggregated_parameters))
        *_, output_home = unpack_context(self.context)
        self.net.save_pretrained(output_home / f"coreopsis-round-{server_round}")

        return aggregated_parameters, aggregated_metrics

    def configure_evaluate(self, server_round: int, parameters, client_manager):
        # each client's evaluation builds a trainer and passes over its whole
        # tuning split, so the aggregate is evaluated only every `evaluate-every`
        # rounds, and after the last; Flower skips a round given no clients
        run_config = self.context.run_config
        every = max(int(run_config.get("evaluate-every", 1)), 1)
        last = int(run_config["num-server-rounds"])
        if server_round % every and server_round != last:
            return []
        return super().configure_evaluate(server_round, parameters, client_manager)


class SaveFedAvg(SaveModelMixin, fl.server.strategy.FedAvg):
    pass


class SaveFedAvgM(SaveModelMixin, fl.server.strategy.FedAvgM):
    pass


class SaveFedAdam(SaveModelMixin, fl.server.strategy.FedAdam):
    pass
