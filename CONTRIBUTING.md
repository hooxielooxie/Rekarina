# Contributing

## The one hard rule

Nothing that came out of the game goes into the repository: no game files, keys, extracted data, recompiled C, compiled binaries, shaders, shader caches, fonts, audio or movies. Not in commits, not in issues, not in pull requests. Only information about the game goes in: addresses, hashes, patch code we wrote, shader and bind-state identifiers.

Two checks enforce this:

- CI runs `tools/check_content.py` on every push and pull request.
- The same check runs before each local commit once you enable the hook:

  ```sh
  git config core.hooksPath .githooks
  ```

A failing check is never bypassed with `--no-verify`. If it flags a file by mistake, change the check in a separate pull request and say why.

Links to game files, keys or firmware in issues or pull requests get the issue closed and the content removed.

## License

Rekarina is under the GNU General Public License, version 3 ([LICENSE](LICENSE)). What you contribute is offered under
the same license.

## Code from other projects

Code may be copied only from projects under MIT, BSD, ISC, zlib or Apache-2.0. Each copy keeps its original header and gets a row in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) with the source commit.

GPL projects (yuzu, suyu, OpenSmash-Ultimate, Unicorn inside the game binary) can be read to understand behaviour, but their code is not copied. Unicorn is fine as a separate test tool.

## Reporting bugs

In the game: Esc, Menu, *Make a problem report*. It writes one zip with the logs, your settings and your hardware, without
your saves or your user name. Attach it to [an issue](https://github.com/hooxielooxie/Rekarina/issues/new/choose) with what
you did, what you saw, and a screenshot if it is about the picture. If the game closed by itself, make the report the next
time it starts: the logs of the last runs are in it.

## Pull requests

- Branch off `dev` and open it against `dev`: that is the source of the newest test build. `main` is the newest stable release.
- One topic per pull request.
- Describe the problem, then what changed.
- Say how you tested it: which version, which scene, how long. For speed or memory: the benchmark (Esc, Menu, *Run the
  benchmark*) before and after, two runs each. Two runs of the same build differ by 2 to 3 %.
- What was measured on one machine stays a default for that kind of machine until somebody measures another.
- These two run without a game's files and are what the checks on GitHub run:

  ```sh
  python tools/check_compile.py --headers     # the runtime compiles; --target windows for the other system
  python tools/run_tests.py                   # the launcher's, the setup's and the build tools' tests (Python 3.14)
  ```

- Nobody presses the merge button: the commits are taken over with you as their author, tested on the machines here, and come
  out with the next test build. GitHub marks the pull request as merged when that build's source reaches `dev`.
- A change to the lifter (`recomp/`) or the CPU headers passes the differential tests in [docs/building.md](docs/building.md), "Checks".
- Commit messages are plain sentences, without `feat:` or other prefixes.
- AI-assisted code is welcome. You are responsible for having read and run it.

## Code and docs

- Code, comments, commit messages and documentation are in English.
- Generated code is never edited by hand: change the generator.
