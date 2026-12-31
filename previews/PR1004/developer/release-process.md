# Release process

This page is for maintainers releasing a new version of `CensoredDistributions`. Releases go to the Julia General registry through the managed GitHub workflows. `/version` and `/register` only work for people with write access.

## Release a version
1. Set the version in the pull request that should ship it. Comment `/version patch`, `/version minor` or `/version major` on it. The Version On Demand workflow bumps `version` in `Project.toml` on that branch.

2. Merge the pull request.

3. Comment `/register` on any issue or pull request, or run the Register workflow from the Actions tab. It asks [JuliaRegistrator](https://github.com/JuliaRegistries/Registrator.jl) to register the head of `main`.

4. JuliaRegistrator opens a pull request on the General registry. Once it merges, TagBot tags the commit and creates the GitHub release.

5. Write the release notes on the GitHub release.

## Release notes

TagBot starts each release with the pull requests merged since the previous tag. Leave that list as it is. Add a short paragraph above it when the release is more than routine. A breaking change always gets one, saying what broke and what to do instead. The docs build reads the published releases into the Release notes page. To fix a note, edit the release.

## Automatic version pull requests

A merge to `main` that leaves the version unchanged triggers the Auto Version Increment workflow. It opens a pull request with the next patch version. Merge it when you want a patch release, then comment `/register`. The Version PR Reaper closes it once `main` reaches or passes that version.

>
> |               Workflow |                                 Runs on |                                                              Does |
> | ----------------------:| ---------------------------------------:| -----------------------------------------------------------------:|
> |      Version On Demand |  A `/version` comment on a pull request |                        Bumps `version` on the pull request branch |
> | Auto Version Increment | A push to `main` with no version change |                                Opens a patch version pull request |
> |      Version PR Reaper |            A push to `main`, and weekly |                    Closes version pull requests `main` has passed |
> |               Register |  A `/register` comment, or a manual run |                          Asks JuliaRegistrator to register `main` |
> |                 TagBot |  JuliaTagBot's comment, or a manual run |                   Tags the release and creates the GitHub release |
> |          Release Nudge |                 Weekly, or a manual run | Opens a `release-nudge` issue while `main` has unreleased changes |
>
>
