# jj helpers from https://olivernguyen.io/w/jj.git/
# Source this from ~/.zshrc:   source ~/path/to/jj.zsh
# Replace you@example.com with your own email(s).

# ---------------------------------------------------------------- core
# j            → focused stack view (jjs)
# j <args>     → jj <args>; retries once after `jj workspace update-stale`
j() {
  local -a cmd
  if [[ -z "$1" ]]; then cmd=(jjs); else cmd=(jj "$@"); fi

  # Run command; capture stderr to a var, keep stdout on the TTY.
  local err
  { err=$("${cmd[@]}" 2>&1 1>&3 3>&-); } 3>&1
  local rc=$?

  if (( rc != 0 )) && [[ "$err" == *"update-stale"* ]]; then
    if jj workspace update-stale >&2; then
      "${cmd[@]}"
      return $?
    fi
  fi

  [[ -n "$err" ]] && print -ru2 -- "$err"
  return $rc
}

# The trunk to compare against: main@origin when the repo has a remote, else main.
_jj_trunk() {
  if [[ -n $(jj log -r 'present(main@origin)' --no-graph -T '"x"' 2>/dev/null) ]]; then
    print -r -- 'main@origin'
  else
    print -r -- 'main'
  fi
}

# Stack view: my commits on top of main, main itself, and anything above @
jjs() {
  local t=$(_jj_trunk)
  jj log -r "(main..@) | ($t..@) | main | $t | @::"
}
# Wider view: one parent below the stack, plus my other children of @-
jm() {
  local t=$(_jj_trunk)
  if [[ -z "$1" ]]; then
    jj log -r "(main..@)- | ($t..@)- | (@-):: & mine() | main | @"
  else
    jj log -r "(main..$1)- | ($1..main)- | $1 | (main..@)- | ($t..@)- | main | @"
  fi
}
jmsg()  { jj log -r "${1:-@}" -T 'description' }
jss()   { jj show "${1:-@}" --summary }   # files changed
jshow() { jj show "${1:-@}" }             # full diff

# ---------------------------------------------------------------- sync
# Rebase each given stack (default: @) onto main
jj_sync() {
  (( $# )) || set -- '@'
  local arg
  for arg in "$@"; do
    jj rebase --ignore-immutable -b "main..$arg" -d 'main'
  done
}
# Rebase EVERY head I authored onto <dest> (default: main) in one operation
jsyncall() {
  local dest="${1:-main}"
  local revset='heads(all() & author("you@example.com"))'
  jj rebase --ignore-immutable -d "$dest" -b "$revset"
  j
}
jsync()     { j && jj_sync "$@" && jclean && j }
jjsync()    { jj git fetch --branch main && jsync "$@" }
jjsyncall() { jj git fetch --branch main && jsyncall "$@" }
jse()       { local rev="${1:-@}"; jsync "$rev" && jj edit "$rev"; j }   # sync, then edit

# ---------------------------------------------------------------- cleanup
jclean() { jj clean && jj-clean-divergent && jj-clean-ci-leaves && jj-clean-not-mine }

# Abandon divergent copies (from mixing jj and git), keeping the current stack and trunk
jj-clean-divergent() {
  local divergent_ids=$(jj log -r 'ancestors(@)' --no-graph | grep '(divergent)' | awk '{print $1}' | sort -u)
  [[ -z "$divergent_ids" ]] && { echo "No divergent commits found"; return 0; }
  local t=$(_jj_trunk) revsets=() id
  while IFS= read -r id; do
    revsets+=("change_id($id) ~ ancestors(@) ~ ::$t")
  done <<< "$divergent_ids"
  jj abandon "${revsets[@]}" --ignore-immutable
}

# Abandon leaf [ci] auto-generated commits that ended up empty or conflicted
jj-clean-ci-leaves() {
  local revset='heads(all()) & description(substring:"[ci]") & (empty() | conflicts())'
  [[ -z $(jj log -r "$revset" --no-graph -T 'change_id.short() ++ "\n"' 2>/dev/null) ]] && return 0
  jj log -r "$revset" --no-graph -T 'change_id.short() ++ "  " ++ description.first_line() ++ "\n"'
  jj abandon -r "$revset" --ignore-immutable
}

# Abandon commits outside main and outside my stack that I didn't author
# (left over after fetching or checking out a teammate's branch)
jj-clean-not-mine() {
  local revset="~::$(_jj_trunk) & ~::@ & ~author(\"you@example.com\")"
  [[ -z $(jj log -r "$revset" --no-graph -T 'change_id.short() ++ "\n"' 2>/dev/null) ]] && return 0
  jj log -r "$revset" --no-graph \
    -T 'change_id.short() ++ "  " ++ author.email() ++ "  " ++ description.first_line() ++ "\n"'
  jj abandon -r "$revset" --ignore-immutable
}

# ---------------------------------------------------------------- editing
jmove() {   # jmove [rev] [dest] — rebase rev (default @) and descendants onto dest (default main)
  jj rebase -s "${1:-@}" -d "${2:-main}" --ignore-immutable
}
jdel() {    # jdel <rev> | jdel -r <revset> ...
  if [[ -z "$1" || "$1" == -* ]]; then jj abandon "$@"; else jj abandon -r "$1"; fi
}
jsq() {     # jsq → squash @ into parent; jsq <rev> → squash <rev> into @
  if [[ -z "$1" ]]; then jj squash --ignore-immutable
  elif [[ "$1" == -* ]]; then jj squash --ignore-immutable "$@"
  else jj squash --ignore-immutable -f "$@"
  fi
}
jrs() {     # jrs <rev> <file>... — restore files from <rev>
  if [[ -z "$1" ]]; then echo "Usage: jrs <change-id> <file>..."
  elif [[ "$1" == -* ]]; then jj restore "$@"
  else jj restore -f "$@"
  fi
}
jnb() { jj new --ignore-immutable -B "${1:-@}" }   # insert a new change before rev
jresolve() { jj resolve -r "${1:-@}" --ignore-immutable }

# Run pre-commit on the files changed in a revset (default: main..@)
jfix() {
  local root=$(jj workspace root 2>/dev/null)
  [[ -z "$root" ]] && { echo "Not in a jj workspace"; return 1; }
  local rev="${1:-main..@}"
  local files=$(jj diff -r "$rev" --name-only 2>/dev/null)
  [[ -z "$files" ]] && { echo "No changed files in $rev"; return 0; }
  if [[ -f "$root/.pre-commit-config.yaml" ]]; then
    (cd "$root" && echo "$files" | xargs pre-commit run --files)
  elif [[ -x "$root/.husky/pre-commit" ]]; then
    (cd "$root" && ./.husky/pre-commit)
  else
    echo "No pre-commit config found"; return 1
  fi
}

# Navigate forward; create a new change at the end of the stack
jnext() { jj --ignore-immutable next 2>/dev/null || jj new }

alias jab="jj absorb --ignore-immutable"
alias jb="jj bookmark"
alias jbc="jj bookmark create"
alias jd="jj describe --ignore-immutable"
alias je="jj edit --ignore-immutable"
alias jn="jj new --ignore-immutable"
alias jn+="jj new --ignore-immutable -A @"
alias jn-="jj new --ignore-immutable -B @"
alias jnn="jj new main"
alias jnm="jj new main"
alias jrb="jj rebase --ignore-immutable"
alias js="jj status"
alias jjgc='jj op abandon ..@- && jj util gc --expire=now'   # reclaim .jj disk space

alias j+="   jnext"
alias j++="  jnext;jnext"
alias j+++=" jnext;jnext;jnext"
alias j+2="  jnext;jnext"
alias j+3="  jnext;jnext;jnext"
alias j-="   jj --ignore-immutable prev"
alias j--="  jj --ignore-immutable prev 2"
alias j---=" jj --ignore-immutable prev 3"
alias j-2="  jj --ignore-immutable prev 2"
alias j-3="  jj --ignore-immutable prev 3"

# ---------------------------------------------------------------- workspaces
# jws                 list workspaces: name + last commit (an empty, undescribed @ shows
#                     its parent); outside a jj repo, lists every repo in _JWS_REPOS
# jws <name>          cd to that workspace (this repo first, then _JWS_REPOS)
# jws .               cd to this repo's default workspace
# jws <subcmd> ...    jj workspace <subcmd> ... (add, forget, list, rename, root, update-stale)
# jcd [name|.]        cd to a workspace root (no name: this workspace's root)
# jcd -r <repo> name  same, in another repo (be|fe|path)
# jwsnew <name>       add a workspace next to this repo, then cd into it
# jwsrm <name>        forget a workspace and delete its directory (asks first)
# jwsclean            forget workspaces whose directory no longer exists
_JWS_REPOS=(~/ws/backend ~/ws/frontend)   # your repos: jws/jcd also search these
_jws_repo() {  # map be|fe|path → repo dir
  case "$1" in
    be|backend)  print -r -- ~/ws/backend ;;
    fe|frontend) print -r -- ~/ws/frontend ;;
    *)           print -r -- "${1:A}" ;;
  esac
}
_jws_root() {  # $1 = repo dir (may be empty = cwd repo), $2 = name
  local -a r; [[ -n $1 ]] && r=(-R "$1")
  command jj $r workspace root --name "$2" --ignore-working-copy 2>/dev/null && return
  # old workspaces have no recorded path; the default one is the repo dir itself
  [[ $2 == default ]] || return 1
  local ws
  if [[ -n $1 ]]; then ws=${1:A}; else ws=$(command jj root --ignore-working-copy 2>/dev/null) || return 1; fi
  # in a secondary workspace .jj/repo is a file pointing at the main checkout's .jj/repo
  if [[ -f $ws/.jj/repo ]]; then
    local rp=$(<$ws/.jj/repo)
    [[ $rp != /* ]] && rp=$ws/.jj/$rp
    ws=${rp:A:h:h}
  fi
  print -r -- "$ws"
}
_JWS_TEMPLATE='name ++ "\t" ++ if(target.empty() && target.description() == "", target.parents().map(|c| c.change_id().short(8) ++ " " ++ c.description().first_line()).join(", "), target.change_id().short(8) ++ " " ++ target.description().first_line()) ++ "\n"'
_JWS_SUBCMDS=(add forget help list rename root update-stale)
_jws_rows() {  # $1 = repo dir (optional) → "name<TAB>last commit" rows
  local -a r; [[ -n $1 ]] && r=(-R "$1")
  command jj $r workspace list --ignore-working-copy -T "$_JWS_TEMPLATE" 2>/dev/null
}
_jws_list() {  # $1 = repo dir (optional); colored when stdout is a terminal
  local -a r names rests; [[ -n $1 ]] && r=(-R "$1")
  local i cur color=never
  [[ -t 1 ]] && color=always
  # the workspace this shell is in (empty when listing another repo)
  [[ -z $1 ]] && cur=$(command jj workspace list --ignore-working-copy -T 'if(target.current_working_copy(), name)' 2>/dev/null)
  # names plain (for padding and the @ match), the commit part colored by jj; same order
  names=(${(f)"$(command jj $r workspace list --ignore-working-copy -T 'name ++ "\n"' 2>/dev/null)"})
  rests=(${(f)"$(command jj $r --color=$color workspace list --ignore-working-copy -T 'if(target.empty() && target.description() == "", target.parents().map(|c| c.change_id().shortest(8) ++ " " ++ if(c.description(), c.description().first_line(), label("description placeholder", "(no description)"))).join(", "), target.change_id().shortest(8) ++ " " ++ if(target.description(), target.description().first_line(), label("description placeholder", "(no description)"))) ++ "\n"' 2>/dev/null)"})
  for (( i = 1; i <= $#names; i++ )); do
    if [[ $names[i] == $cur ]]; then
      [[ $color == always ]] && print -rn -- $'\e[1;32m'
      printf '@ %-24s' "$names[i]"
    else
      [[ $color == always ]] && print -rn -- $'\e[1;36m'
      printf '  %-24s' "$names[i]"
    fi
    [[ $color == always ]] && print -rn -- $'\e[0m'
    print -r -- " $rests[i]"
  done
}
_jws_in_repo() { command jj root --ignore-working-copy >/dev/null 2>&1 }
unalias jws 2>/dev/null
function jws {
  if (( ! $# )); then
    if _jws_in_repo; then _jws_list; return; fi
    local repo
    for repo in $_JWS_REPOS; do print -P "%B${repo/#$HOME/~}%b"; _jws_list "$repo"; done
    return
  fi
  if [[ $1 == . ]]; then
    jcd .; return
  fi
  if (( ${_JWS_SUBCMDS[(Ie)$1]} )) || [[ $1 == -* ]]; then
    command jj workspace "$@"; return
  fi
  (( $# == 1 )) || { print -ru2 -- "jws: '$1' is not a jj workspace subcommand"; return 2; }
  jcd "$1"
}
# Completion: the same rows `jws` prints ("@" + name + last commit, jj's colors), plus
# "." and the jj workspace subcommands. Colors are set per row via list-colors.
_JWS_COMP_TEMPLATE='name ++ "\x1f" ++ if(target.current_working_copy(), "@") ++ "\x1f" ++ if(target.empty() && target.description() == "", target.parents().map(|c| c.change_id().shortest(8).prefix() ++ "\x1f" ++ c.change_id().shortest(8).rest() ++ "\x1f" ++ if(c.description(), c.description().first_line(), "(no description)")).join(""), target.change_id().shortest(8).prefix() ++ "\x1f" ++ target.change_id().shortest(8).rest() ++ "\x1f" ++ if(target.description(), target.description().first_line(), "(no description)")) ++ "\n"'
_JWS_C_CUR='1;32' _JWS_C_NAME='1;36' _JWS_C_PREFIX='1;38;5;5' _JWS_C_REST='38;5;8' _JWS_C_DESC='38;2;175;185;254'
_jws_complete_names() {  # $1 = 1 to also offer "." (the default workspace)
  local -a rows names displays colors; local repo row name cur prefix rest desc mark inrepo
  _jws_in_repo && inrepo=1
  if [[ -n $inrepo ]]; then
    rows=(${(f)"$(command jj workspace list --ignore-working-copy -T "$_JWS_COMP_TEMPLATE" 2>/dev/null)"})
  else
    for repo in $_JWS_REPOS; do
      rows+=(${(f)"$(command jj -R "$repo" workspace list --ignore-working-copy -T "$_JWS_COMP_TEMPLATE" 2>/dev/null)"})
    done
  fi
  for row in $rows; do
    IFS=$'\x1f' read -r name cur prefix rest desc <<<"$row"
    [[ -z $inrepo ]] && cur=  # with -R, "current" is just each repo's default
    mark='  '; [[ $cur == @ ]] && mark='@ '
    names+=("$name")
    displays+=("$(printf '%s%-24s %s%s %s' "$mark" "$name" "$prefix" "$rest" "$desc")")
    colors+=("=(#b)(${(b)mark})(${(b)name})( #)(${(b)prefix})(${(b)rest})( *)=0=${${cur:+$_JWS_C_CUR}:-0}=${${cur:+$_JWS_C_CUR}:-$_JWS_C_NAME}=0=$_JWS_C_PREFIX=$_JWS_C_REST=$_JWS_C_DESC")
  done
  if [[ $1 == 1 ]]; then
    names+=(.)
    displays+=("$(printf '  %-24s %s' . 'default workspace of this repo')")
    colors+=("=(#b)(  )(.)( *)=0=0=$_JWS_C_NAME=2")
  fi
  zstyle ":completion:${curcontext}:workspaces" list-colors $colors
  local expl
  _wanted workspaces expl 'workspace' compadd -l -d displays -- $names
}
_jws_complete() {
  if (( CURRENT == 2 )); then
    _jws_complete_names 1
    compadd -J subcommands -X $'\n%Bjj workspace subcommands%b' -- $_JWS_SUBCMDS
  elif [[ ${words[2]} == (forget|rename|root) ]]; then
    _jws_complete_names
  fi
}
_jcd_complete() {
  if [[ ${words[CURRENT-1]} == -r ]]; then compadd be fe; return; fi
  _jws_complete_names 1
}
_jwsrm_complete() { _jws_complete_names }
unalias jcd 2>/dev/null
function jcd {
  local repo
  if [[ $1 == -r ]]; then repo=$(_jws_repo "$2"); shift 2; fi
  if [[ $1 == . ]]; then  # the default workspace: this repo's, else backend's
    [[ -z $repo ]] && ! _jws_in_repo && repo=$(_jws_repo be)
    set -- default
  fi
  if [[ -z $1 ]]; then
    cd "$(command jj ${repo:+-R} $repo root --ignore-working-copy)" ; return
  fi
  local root
  if [[ -n $repo ]]; then
    root=$(_jws_root "$repo" "$1")
  else
    root=$(_jws_root "" "$1")
    if [[ -z $root ]]; then  # outside the repo, or not this repo's workspace: try the known repos
      for repo in $_JWS_REPOS; do
        root=$(_jws_root "$repo" "$1") && break
      done
    fi
  fi
  [[ -n $root ]] || { print -ru2 -- "jcd: no workspace named '$1'"; return 1; }
  cd "$root"
}
(( $+functions[compdef] )) && { compdef _jws_complete jws; compdef _jcd_complete jcd; compdef _jwsrm_complete jwsrm; }
jwsnew() {
  [[ -n $1 ]] || { print -ru2 -- "usage: jwsnew <name>"; return 2; }
  local root; root=$(command jj root --ignore-working-copy) || return
  local dir="${root:h}/${root:t}.$1"
  command jj workspace add --name "$1" "$dir" && cd "$dir"
}
jwsrm() {
  [[ -n $1 ]] || { print -ru2 -- "usage: jwsrm <name>"; return 2; }
  [[ $1 == default ]] && { print -ru2 -- "jwsrm: refusing to remove the default workspace"; return 1; }
  local repo root
  for repo in "$(command jj root --ignore-working-copy 2>/dev/null)" $_JWS_REPOS; do
    [[ -n $repo ]] || continue
    root=$(_jws_root "$repo" "$1") && break
  done
  [[ -n $root ]] || { print -ru2 -- "jwsrm: no workspace named '$1'"; return 1; }
  print -r -- "forget '$1' in ${repo/#$HOME/~} and delete ${root/#$HOME/~}?"
  read -q "?[y/N] " || { print; return 1; }
  print
  [[ $PWD == $root* ]] && cd "$repo"
  command jj -R "$repo" workspace forget "$1" && rm -rf -- "$root"
}
jwsclean() {
  local repo line name root
  for repo in $_JWS_REPOS; do
    command jj -R "$repo" workspace list --ignore-working-copy -T 'name ++ "\n"' 2>/dev/null | while IFS= read -r name; do
      root=$(command jj -R "$repo" workspace root --name "$name" --ignore-working-copy 2>/dev/null)
      if [[ -n $root && ! -d $root ]]; then
        print -r -- "forget $name (${root/#$HOME/~} is gone)"
        command jj -R "$repo" workspace forget "$name"
      fi
    done
  done
}
