#!/usr/bin/env bash
if [ -n "${BASH_VERSION:-}" ]; then
  _GOANGEL_SELF="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  _GOANGEL_SELF="${(%):-%x}"
else
  _GOANGEL_SELF="$0"
fi
GOANGEL_DIR="$(cd "$(dirname "${_GOANGEL_SELF}")" && pwd)"
export GOANGEL_DIR

_goangel_py() {
  if command -v python3 >/dev/null 2>&1; then
    python3 "$@"
  else
    python "$@"
  fi
}

_goangel_here() {
  case "${PWD}/" in
    "${GOANGEL_DIR}"/*) return 0 ;;
  esac
  echo "❌ Commande du dossier : se placer d'abord dans ${GOANGEL_DIR}"
  return 1
}

_goangel_mode() {
  _goangel_here || return 1
  _goangel_py "${GOANGEL_DIR}/ops.py" mode "$1"
}

BASE() {
  _goangel_here || return 1
  _goangel_py "${GOANGEL_DIR}/ops.py" base "$@"
}

NSR() { _goangel_mode NSR; }
NSD() { _goangel_mode NSD; }
SDA() { _goangel_mode SDA; }
SRA() { _goangel_mode SRA; }
HS()  { _goangel_mode HS; }

NO_SAVED_RUNNER() { _goangel_mode NSR; }
NO_SAVED_DRIVE() { _goangel_mode NSD; }
SAVED_DRIVE_ALLS() { _goangel_mode SDA; }
SAVED_RUNNER_ALLS() { _goangel_mode SRA; }
HYBRIDE_SAVED() { _goangel_mode HS; }

NO() {
  case "$(echo "$*" | tr 'a-z' 'A-Z')" in
    "SAVED RUNNER") _goangel_mode NSR ;;
    "SAVED DRIVE") _goangel_mode NSD ;;
    *) echo "❌ Syntaxe : NO SAVED RUNNER | NO SAVED DRIVE" ; return 2 ;;
  esac
}

SAVED() {
  case "$(echo "$*" | tr 'a-z' 'A-Z')" in
    "DRIVE ALLS"|"DRIVE ALL") _goangel_mode SDA ;;
    "RUNNER ALLS"|"RUNNER ALL") _goangel_mode SRA ;;
    *) echo "❌ Syntaxe : SAVED DRIVE ALLS | SAVED RUNNER ALLS" ; return 2 ;;
  esac
}

HYBRIDE() {
  case "$(echo "$*" | tr 'a-z' 'A-Z')" in
    "SAVED") _goangel_mode HS ;;
    *) echo "❌ Syntaxe : HYBRIDE SAVED" ; return 2 ;;
  esac
}

help() {
  if [ "$#" -eq 0 ] && case "${PWD}/" in "${GOANGEL_DIR}"/*) true ;; *) false ;; esac; then
    _goangel_py "${GOANGEL_DIR}/ops.py" help
  else
    builtin help "$@"
  fi
}

if [ -n "${BASH_VERSION:-}" ] && [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  _cmd="$(echo "${1:-help}" | tr 'a-z' 'A-Z')"
  [ "$#" -gt 0 ] && shift
  case "${_cmd}" in
    HELP) _goangel_py "${GOANGEL_DIR}/ops.py" help ;;
    BASE) _goangel_py "${GOANGEL_DIR}/ops.py" base "$@" ;;
    NO|SAVED|HYBRIDE) "${_cmd}" "$@" ;;
    *) _goangel_py "${GOANGEL_DIR}/ops.py" mode "${_cmd} $*" ;;
  esac
fi
