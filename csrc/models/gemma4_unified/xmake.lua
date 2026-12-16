option("gemma4-unified-metax")
    set_default(false)
    set_showmenu(true)
    set_description("Build the Gemma 4 Unified text model for MetaX")
option_end()

rule("gemma4_unified.metax")
    set_extensions(".maca")
    on_buildcmd_file(function (target, batchcmds, sourcefile, opt)
        local maca = os.getenv("MACA_PATH") or "/opt/maca"
        local compiler = path.join(maca, "mxgpu_llvm/bin/mxcc")
        local objectfile = target:objectfile(sourcefile)
        batchcmds:show_progress(opt.progress, "compiling MetaX kernel %s", sourcefile)
        batchcmds:mkdir(path.directory(objectfile))
        batchcmds:vrunv(compiler, {
            "-x", "maca", "-std=c++17", "-O2", "-fPIC", "-ffp-contract=off",
            "-I" .. path.join(maca, "include"),
            "-I" .. path.join(maca, "tools/cu-bridge/include"),
            "-c", sourcefile, "-o", objectfile
        })
        table.insert(target:objectfiles(), objectfile)
        batchcmds:add_depfiles(sourcefile, path.join(path.directory(sourcefile), "gemma4_unified_metax.hpp"))
        batchcmds:set_depmtime(os.mtime(objectfile))
        batchcmds:set_depcache(target:dependfile(objectfile))
    end)
rule_end()
