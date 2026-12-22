#!/usr/bin/env bash
# macos_ci_env.sh — Shared environment & 16GB memory-safe throttling helper for
# self-hosted macOS GitHub Actions runners (MacMini M6).
#
# Subcommands:
#   setup-github-env   Write Homebrew/.NET/Cargo paths to GITHUB_PATH and export
#                      DOTNET_ROOT + MoltenVK ICD paths to GITHUB_ENV.
#   ensure-naga        Ensure WGSL->SPIR-V compiler `naga` (brew naga-cli) is
#                      available and export PRIMAL_CI_NAGA to GITHUB_ENV.
#   ensure-bash5       Ensure Homebrew bash 5 is installed (macOS /bin/bash 3.2
#                      crashes with SIGBUS/SIGABRT in VulkanShaderFreshnessGate).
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
        for p in /opt/homebrew/bin /opt/homebrew/sbin /usr/local/bin /usr/local/share/dotnet "$HOME/.dotnet" "$HOME/.cargo/bin"; do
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

    ensure-naga)
        find_naga() {
            for cand in \
                "${PRIMAL_CI_NAGA:-}" \
                "$(command -v naga 2>/dev/null || true)" \
                /opt/homebrew/bin/naga \
                /usr/local/bin/naga \
                "$HOME/.cargo/bin/naga"; do
                if [ -n "$cand" ] && [ -x "$cand" ]; then
                    if "$cand" --version 2>&1 | grep -qiE 'naga|[0-9]+\.[0-9]+'; then
                        echo "$cand"
                        return 0
                    fi
                fi
            done
            return 1
        }

        NAGA_BIN="$(find_naga || true)"
        if [ -z "$NAGA_BIN" ]; then
            if command -v brew >/dev/null 2>&1; then
                echo "naga not found — installing bottled naga-cli via Homebrew..." >&2
                HOMEBREW_NO_AUTO_UPDATE=1 brew install naga-cli >&2
                NAGA_BIN="$(find_naga || true)"
            fi
        fi
        if [ -z "$NAGA_BIN" ]; then
            echo "ERROR: naga (naga-cli) not found and could not be installed." >&2
            echo "Install via: brew install naga-cli" >&2
            exit 1
        fi
        echo "Using naga: ${NAGA_BIN} ($("${NAGA_BIN}" --version 2>&1 | head -n 1))" >&2
        if [ -n "${GITHUB_ENV:-}" ]; then
            echo "PRIMAL_CI_NAGA=${NAGA_BIN}" >> "${GITHUB_ENV}"
        fi
        echo "${NAGA_BIN}"
        ;;

    ensure-bash5)
        BASH_BIN=""
        for cand in /opt/homebrew/bin/bash /usr/local/bin/bash; do
            if [ -x "$cand" ] && "$cand" --version | head -n 1 | grep -qE 'version [5-9]\.'; then
                BASH_BIN="$cand"
                break
            fi
        done
        if [ -z "$BASH_BIN" ] && command -v brew >/dev/null 2>&1; then
            echo "Homebrew bash 5 not found — installing bottled bash via Homebrew..." >&2
            HOMEBREW_NO_AUTO_UPDATE=1 brew install bash >&2
            for cand in /opt/homebrew/bin/bash /usr/local/bin/bash; do
                if [ -x "$cand" ]; then
                    BASH_BIN="$cand"
                    break
                fi
            done
        fi
        if [ -n "$BASH_BIN" ]; then
            echo "Using bash 5: ${BASH_BIN} ($("${BASH_BIN}" --version | head -n 1))" >&2
        else
            echo "WARNING: bash 5 unavailable; falling back to system /bin/bash" >&2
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
        echo "Usage: $0 {setup-github-env|ensure-naga|ensure-bash5|jobs|run <cmd...>}" >&2
        exit 2
        ;;
esac
