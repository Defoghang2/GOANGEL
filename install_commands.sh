#!/usr/bin/env bash
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LINE="[ -f \"${DIR}/goangel_cmds.sh\" ] && . \"${DIR}/goangel_cmds.sh\""
MARK="# GOANGEL commandes du dossier"
installed=0
for rc in "${HOME}/.bashrc" "${HOME}/.zshrc"; do
  if [ "${rc}" = "${HOME}/.bashrc" ] || [ -f "${rc}" ]; then
    touch "${rc}"
    if ! grep -qF "${MARK}" "${rc}"; then
      printf '\n%s\n%s\n' "${MARK}" "${LINE}" >> "${rc}"
    fi
    installed=1
  fi
done
chmod +x "${DIR}/goangel_cmds.sh" "${DIR}/install_commands.sh" 2>/dev/null
if [ "${installed}" = "1" ]; then
  echo "✅ Commandes installées : BASE NSR NSD SDA SRA HS help (rouvrir le terminal ou : source ~/.bashrc)"
fi
