# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from argparse import ArgumentParser
from argparse import Namespace

from ..config.encode import EncodeConfiguration
from ..latent import LatentEncoder
from . import Command


class EncodeCmd(Command):
    """Encode physical snapshots into an Anemoi latent dataset."""

    def add_arguments(self, command_parser: ArgumentParser) -> None:
        command_parser.add_argument("--defaults", action="append", help="Sources of default values.")
        command_parser.add_argument("config", help="Path to the encoding YAML configuration.")
        command_parser.add_argument("overrides", nargs="*", help="Overrides as key=value")

    def run(self, args: Namespace) -> None:
        config = EncodeConfiguration.load(args.config, args.overrides, defaults=args.defaults)
        LatentEncoder(config).execute()


command = EncodeCmd
