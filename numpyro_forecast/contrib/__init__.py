#   Copyright 2027 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Optional extension backends for `numpyro_forecast`.

Each submodule wires a soft dependency (installed via a ``pyproject`` extra)
into the core resolution layer. No extra is imported at package import time:
importing `numpyro_forecast` binds ``numpyro_forecast.contrib.dynestyx`` (so the
docs can introspect it) but never pulls in ``dynestyx`` itself, which
`numpyro_forecast.optional.require()` loads at first use. Import the concrete
backend explicitly, e.g. ``from numpyro_forecast.contrib.dynestyx import
state_space``.
"""
