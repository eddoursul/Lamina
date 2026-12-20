// include/lamina/nemochonk/engine.hpp - the NemoChonk (GGUF architecture nemochonk: Mistral 5 Nano) engine path as a
// library: `lamina-engine` hands a nemochonk model to it at the top of main (the family switch), and lamina-nemochonk
// is a thin wrapper around the same entry point.  See src/nemochonk/nemochonk_serve.cpp (and nemochonk_engine.hpp,
// the engine).
#pragma once

namespace lamina::nemochonk {

/// The engine's command line (lamina-engine's flag names where they mean the same thing: --native / --model,
/// --max-context, --tokens, --n, --force, --dump-full-logits).  Returns the process exit code.
int run(int argc, char** argv);

/// run()'s parse of the command line alone: 0, else the exit code with the reason on stderr.
int check_args(int argc, char** argv);

}   // namespace lamina::nemochonk
