#!/usr/bin/env bash
# macos_ci_env.sh — Shared environment & 16GB memory-safe throttling helper for
# self-hosted macOS GitHub Actions runners (MacMini M6).
#
# Subcommands:
#   setup-github-env   Write Homebrew/.NET paths to GITHUB_PATH and export
#                      DOTNET_ROOT + MoltenVK ICD paths to GITHUB_ENV.
#   jobs               Print safe parallel compile job count (capped at 4 on
#                      <=24GB unified-memory Macs to avoid swap freeze).
#   run <cmd...>       Run command under `caffeinate -i -s nice -n 10` so
#                      MacMini never enters idle/system sleep mid-job (which
#                      otherwise triggers GitHub's 10-minute lost-heartbeat
#                      cancellation) while keeping UI/heartbeat responsive.
set -euo pipefail

cmd="${1:-}"
shift || true
case "$cmd" in
    setup-github-env)
        for p in /opt/homebrew/bin /opt/homebrew/sbin /usr/local/bin /usr/local/share/dotnet "$HOME/.dotnet"; do
            if [ -d "$p" ]; then
                echo "$p" >> "${GITHUB_PATH:?GITHUB_PATH not set}"
            fi
        done

        # Homebrew dotnet lives under .../opt/dotnet/libexec; apphosts need DOTNET_ROOT.
        if [ -z "${DOTNET_ROOT:-}" ]; then
            for root in /opt/homebrew/opt/dotnet/libexec /usr/local/opt/dotnet/libexec /usr/local/share/dotnet "$HOME/.dotnet"; do
                if [ -d "$root/host/fxr" ]; then
                    echo "DOTNET_ROOT=$root" >> "${GITHUB_ENV:?GITHUB_ENV not set}"
                    break
                fi
            done
        fi

        # Ensure Vulkan loader finds MoltenVK ICD (LunarG or Homebrew install).
        if [ -z "${VK_DRIVER_FILES:-}" ] && [ -z "${VK_ICD_FILENAMES:-}" ]; then
            for icd in \
                /usr/local/share/vulkan/icd.d/MoltenVK_icd.json \
                /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
                /opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json; do
                if [ -f "$icd" ]; then
                    echo "VK_DRIVER_FILES=$icd" >> "${GITHUB_ENV:?GITHUB_ENV not set}"
                    echo "VK_ICD_FILENAMES=$icd" >> "${GITHUB_ENV:?GITHUB_ENV not set}"
                    break
                fi
            done
        fi
        ;;

    jobs)
        MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
        NCPU="$(sysctl -n hw.ncpu)"
        CPU_JOBS=$(( NCPU > 2 ? NCPU - 2 : 1 ))
        MEM_JOBS=$(( MEM_GB / 4 ))
        if [ "$MEM_JOBS" -lt 1 ]; then
            MEM_JOBS=1
        fi
        JOBS=$(( CPU_JOBS < MEM_JOBS ? CPU_JOBS : MEM_JOBS ))
        if [ "$MEM_GB" -le 24 ] && [ "$JOBS" -gt 4 ]; then
            JOBS=4
        fi
        echo "$JOBS"
        ;;

    run)
        if [ $# -eq 0 ]; then
            echo "Usage: $0 run <command...>" >&2
            exit 2
        fi
        if command -v caffeinate >/dev/null 2>&1; then
            exec caffeinate -i -s nice -n 10 "$@"
        else
            exec nice -n 10 "$@"
        fi
        ;;

    *)
        echo "Usage: $0 {setup-github-env|jobs|run <cmd...>}" >&2
        exit 2
        ;;
esac
