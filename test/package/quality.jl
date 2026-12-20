# MANAGED by EpiAwarePackageTools.scaffold — do not edit by hand.
# Re-run `scaffold(pkgdir(MyPackage))` to update; the scheduled template-sync
# regenerates this file. Package-specific inputs (ignore lists, extension
# names, broken quarantines) live in the package-owned `qa_config.jl`.
#
# Standard package-quality testset. Routes every generic QA check through the
# shared EpiAwarePackageTools helpers over the package's own module, supplied
# by `qa_config.jl`'s `QA_CONFIG` NamedTuple (see the template for fields).

@testitem "Quality: Aqua" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    test_aqua(QA_CONFIG.mod; QA_CONFIG.aqua...)
end

@testitem "Quality: ExplicitImports" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    test_explicit_imports(QA_CONFIG.mod; ignore = QA_CONFIG.ei_ignore)
end

@testitem "Quality: import centralisation" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    test_import_centralisation(QA_CONFIG.mod)
end

@testitem "Quality: docstring format" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    test_docstring_format(
        QA_CONFIG.mod;
        crossref_ignore = QA_CONFIG.crossref_ignore,
        QA_CONFIG.docstring...
    )
end

@testitem "Quality: README sections" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # `readme` is a newer `QA_CONFIG` field; an adopter predating it has none.
    # Default to the repo-root README with standard sections rather
    # than erroring; warn so a typoed key doesn't silently revert.
    cfg = if hasproperty(QA_CONFIG, :readme)
        QA_CONFIG.readme
    else
        @warn "QA_CONFIG has no `readme` field; checking the repo-root " *
            "README with the standard sections. Add one to qa_config.jl " *
            "to configure (or confirm) this."
        (; path = joinpath(@__DIR__, "..", ".."))
    end
    # The per-check wording flags are not `test_readme_sections` keywords.
    flags = (:path, :placeholders, :prose, :bullets)
    test_readme_sections(
        cfg.path;
        (k => v for (k, v) in pairs(cfg) if k ∉ flags)...
    )
end

@testitem "Quality: README wording" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # On by default. A package switches one check off deliberately with
    # `placeholders = false`, `prose = false` or `bullets = false` in the
    # `readme` field of `qa_config.jl`.
    cfg = if hasproperty(QA_CONFIG, :readme)
        QA_CONFIG.readme
    else
        (; path = joinpath(@__DIR__, "..", ".."))
    end
    get(cfg, :placeholders, true) && test_readme_placeholders(cfg.path)
    get(cfg, :prose, true) && test_readme_prose(cfg.path)
    get(cfg, :bullets, true) && test_readme_bullets(cfg.path)
end

@testitem "Quality: docs prose" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # `docs` is an optional `QA_CONFIG` field: `(; ignore = [...])` names
    # files, relative to the package root, to skip, and `banned`,
    # `max_sentence_words` and `dirs` change the checks. `(; enabled = false)`
    # switches the check off, with a comment saying why.
    cfg = hasproperty(QA_CONFIG, :docs) ? QA_CONFIG.docs : (;)
    flags = (:enabled,)
    get(cfg, :enabled, true) && test_docs_prose(
        joinpath(@__DIR__, "..", "..");
        (k => v for (k, v) in pairs(cfg) if k ∉ flags)...
    )
end

@testitem "Quality: docs logo" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # On by default. `docs_logo = false` in `qa_config.jl` switches it off,
    # with a comment saying why.
    enabled = hasproperty(QA_CONFIG, :docs_logo) ? QA_CONFIG.docs_logo : true
    enabled && test_docs_logo(joinpath(@__DIR__, "..", ".."))
end

@testitem "Quality: docs pages in sync" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # On by default; an older `qa_config.jl` without the field gets the
    # check. A package-owned `docs/pages.jl` (no managed header) is skipped.
    in_sync = if hasproperty(QA_CONFIG, :docs_pages_in_sync)
        QA_CONFIG.docs_pages_in_sync
    else
        true
    end
    in_sync && test_docs_pages_in_sync(joinpath(@__DIR__, "..", ".."))
end

@testitem "Quality: doctest" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    test_doctest(QA_CONFIG.mod)
end

@testitem "Quality: formatting" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # Always run through the isolated `test/formatter` environment, so its
    # managed Runic pin is the only pin and the shared test environment's
    # Runic bound does not matter. `QA_CONFIG.formatter_env`
    # overrides the path when set.
    env = if hasproperty(QA_CONFIG, :formatter_env)
        QA_CONFIG.formatter_env
    else
        joinpath(@__DIR__, "..", "formatter")
    end
    test_formatting(QA_CONFIG.mod; env = env)
end

@testitem "Quality: linting (JET)" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    test_linting(QA_CONFIG.mod; env = QA_CONFIG.jet_env)
end

@testitem "Quality: extension ambiguities" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    for ext in QA_CONFIG.extensions
        # Load the trigger packages, then check the extension's surface.
        for trigger in ext.triggers
            Base.require(Main, Symbol(trigger))
        end
        test_ext_ambiguities(
            QA_CONFIG.mod, ext.name;
            prefixes = ext.prefixes,
            expect_phantoms = get(ext, :expect_phantoms, false),
            broken = get(ext, :broken, false)
        )
    end
end

@testitem "Quality: no development history in comments" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # `history` is an optional `QA_CONFIG` field: `(; ignore = [...])` names
    # files, relative to the package root, to skip.
    cfg = hasproperty(QA_CONFIG, :history) ? QA_CONFIG.history : (;)
    test_comment_history(joinpath(@__DIR__, "..", ".."); cfg...)
end

@testitem "Quality: source style" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # `style` is an optional `QA_CONFIG` field: `(; ignore = [...])` names
    # files, relative to the package root, to skip, and `max_width` and `dirs`
    # change the column limit and the directories scanned.
    cfg = hasproperty(QA_CONFIG, :style) ? QA_CONFIG.style : (;)
    root = joinpath(@__DIR__, "..", "..")
    EpiAwarePackageTools.test_source_style(root; cfg...)
end

@testitem "Quality: source paths" tags = [:quality] begin
    using EpiAwarePackageTools
    EpiAwarePackageTools.test_source_paths(joinpath(@__DIR__, "..", ".."))
end

@testitem "Quality: source pins" tags = [:quality] begin
    using EpiAwarePackageTools
    include(joinpath(@__DIR__, "qa_config.jl"))
    # `pins` is an optional `QA_CONFIG` field: `(; ignore = ["Name"])` names
    # packages to leave out, and `(; enabled = false)` switches the check off,
    # with a comment saying why.
    cfg = hasproperty(QA_CONFIG, :pins) ? QA_CONFIG.pins : (;)
    get(cfg, :enabled, true) && EpiAwarePackageTools.test_source_pins(
        joinpath(@__DIR__, "..", ".."); ignore = get(cfg, :ignore, String[])
    )
end

@testitem "Quality: no release-notes file" tags = [:quality] begin
    using EpiAwarePackageTools
    test_no_news_file(joinpath(@__DIR__, "..", ".."))
end
