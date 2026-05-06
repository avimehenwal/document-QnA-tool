# Issues Faced

## Poetry torch installation issues

```sh
❯ poetry add langchain langchain-core langchain-community
The following packages are already present in the pyproject.toml and will be skipped:

  - langchain
  - langchain-core

If you want to update it to the latest compatible version, you can use `poetry update package`.
If you prefer to upgrade it to the latest available version, you can use `poetry add package@latest`.

Using version ^0.4.1 for langchain-community

Updating dependencies
Resolving dependencies... (0.9s)

Package operations: 3 installs, 1 update, 0 removals

  - Downgrading torch (2.11.0 -> 2.7.1): Failed

    | Unable to find installation candidates for torch (2.7.1)
    |
    | This is likely not a Poetry issue.
    |
    |   - 24 candidate(s) were identified for the package
    |   - 24 wheel(s) were skipped as your project's environment does not support the identified abi tags
    |
    | Solutions:
    | Make sure the lockfile is up-to-date. You can try one of the following;
    |
    |     1. Regenerate lockfile: poetry lock --no-cache --regenerate
    |     2. Update package     : poetry update --no-cache torch
    |
    | If any of those solutions worked, you will have to clear your caches using (poetry cache clear --all).
    |
    | If neither works, please first check to verify that the torch has published wheels available from your configured source that are compatible with your environment- ie. operating system, architecture (x86_64, arm64 etc.), python interpreter.
    |
    | You can also run your poetry command with -v to see more information.
```