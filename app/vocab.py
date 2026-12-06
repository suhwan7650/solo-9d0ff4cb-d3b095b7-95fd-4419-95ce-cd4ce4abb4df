"""两版词表定义。

关键约束（对应需求）：
* v1 与 v2 的词项集合完全相同；
* 特殊词（pad/bos/eos/unk）的角色依旧绑定在同一个词项上，不新增、不删除、不改角色；
* v2 与 v1 的唯一区别是词元编号被重排（一个固定的置换）。

约定 v1 的编号就是“规范编号”(canonical id)。模型内部永远只按规范编号运算，
v2 请求在入口处把编号换算成规范编号，出口处再换算回请求版本的编号，
从而保证同一个模型、同一串词在两版编号下得分完全一致。
"""

from __future__ import annotations

from dataclasses import dataclass

# --- 特殊词：角色 -> 词项，两版共用同一份定义 -------------------------------
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
# 词项 -> 角色
SPECIAL_ROLES = {
    PAD_TOKEN: "pad",
    BOS_TOKEN: "bos",
    EOS_TOKEN: "eos",
    UNK_TOKEN: "unk",
}
# 角色 -> 词项
ROLE_TO_TOKEN = {role: token for token, role in SPECIAL_ROLES.items()}

# --- 规范词表（下标即 v1 编号 / 规范编号）-----------------------------------
CANON_TOKENS = SPECIAL_TOKENS + (
    "the", "cat", "dog", "sits", "runs", "on", "mat", "roof",
    "a", "big", "small", "jumps", "over", "lazy", "happy", "fast",
)
VOCAB_SIZE = len(CANON_TOKENS)  # 4 个特殊词 + 16 个普通词 = 20
TOKEN_TO_CANON = {token: idx for idx, token in enumerate(CANON_TOKENS)}

# --- v2 编号重排表 -----------------------------------------------------------
# 下标 = 规范编号(v1 编号)，值 = 该词项在 v2 中的编号。
# 这是 0..19 的一个固定置换：只换编号，不换词项、不换角色。
V2_ID_FROM_CANON = (
    12, 4, 17, 7, 19, 1, 10, 15, 0, 8,
    14, 3, 18, 6, 11, 2, 16, 5, 13, 9,
)
V1_ID_FROM_CANON = tuple(range(VOCAB_SIZE))


@dataclass(frozen=True)
class VocabVersion:
    """一个不可变的词表版本，提供该版本编号与规范编号之间的双向换算。"""

    name: str
    # 下标 = 该版本编号，值 = 词项
    tokens: tuple[str, ...]
    # 该版本编号 -> 规范编号
    to_canonical: tuple[int, ...]
    # 规范编号 -> 该版本编号
    from_canonical: tuple[int, ...]

    def token_for_id(self, version_id: int) -> str:
        return self.tokens[version_id]

    def id_for_token(self, token: str) -> int:
        return self.from_canonical[TOKEN_TO_CANON[token]]

    def role_for_id(self, version_id: int) -> str | None:
        return SPECIAL_ROLES.get(self.tokens[version_id])

    def special_id(self, role: str) -> int:
        """按角色取特殊词在本版本中的编号（角色照旧，编号可能不同）。"""
        return self.id_for_token(ROLE_TO_TOKEN[role])

    def to_canon_id(self, version_id: int) -> int:
        return self.to_canonical[version_id]

    def from_canon_id(self, canon_id: int) -> int:
        return self.from_canonical[canon_id]


def _build_version(name: str, id_from_canon: tuple[int, ...]) -> VocabVersion:
    if sorted(id_from_canon) != list(range(VOCAB_SIZE)):
        raise ValueError(f"{name} 的编号映射必须是 0..{VOCAB_SIZE - 1} 的一个置换")
    tokens: list[str] = [""] * VOCAB_SIZE
    to_canonical = [0] * VOCAB_SIZE
    for canon_id, version_id in enumerate(id_from_canon):
        tokens[version_id] = CANON_TOKENS[canon_id]
        to_canonical[version_id] = canon_id
    return VocabVersion(
        name=name,
        tokens=tuple(tokens),
        to_canonical=tuple(to_canonical),
        from_canonical=tuple(id_from_canon),
    )


V1 = _build_version("v1", V1_ID_FROM_CANON)
V2 = _build_version("v2", V2_ID_FROM_CANON)
VERSIONS: dict[str, VocabVersion] = {"v1": V1, "v2": V2}


def validate_versions() -> None:
    """启动自检：确认 v2 相对 v1 只做了编号重排。

    校验内容：
    1. 两版词项多重集合完全一致；
    2. 双向编号映射互为逆映射；
    3. 特殊词角色绑定在相同词项上（角色不随编号变化）；
    4. v2 确实发生了重排，且是合法置换。
    """

    if set(V1.tokens) != set(V2.tokens):
        raise ValueError("两版词表的词项集合必须一致")
    if len(V2.tokens) != VOCAB_SIZE or len(set(V2.tokens)) != VOCAB_SIZE:
        raise ValueError("v2 词项必须与 v1 等长且无重复")

    for version in (V1, V2):
        for version_id in range(VOCAB_SIZE):
            canon_id = version.to_canon_id(version_id)
            if version.from_canon_id(canon_id) != version_id:
                raise ValueError(f"{version.name} 双向编号映射不互逆")
            if version.token_for_id(version_id) != CANON_TOKENS[canon_id]:
                raise ValueError(f"{version.name} 编号对应的词项与规范词表不一致")

    for role, token in ROLE_TO_TOKEN.items():
        for version in (V1, V2):
            sid = version.special_id(role)
            if version.token_for_id(sid) != token:
                raise ValueError(f"{version.name} 特殊词角色 {role} 绑定的词项发生变化")
            if version.role_for_id(sid) != role:
                raise ValueError(f"{version.name} 特殊词角色 {role} 查询不一致")

    if V2.tokens == V1.tokens:
        raise ValueError("v2 必须相对 v1 重排编号")
