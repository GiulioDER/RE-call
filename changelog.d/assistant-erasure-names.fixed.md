* With an assistant memo folder on (`RECALL_ASSISTANT_MEMOS`), `recall_forget`, `recall_withdraw`
  and `recall_forget_memo` erase a memo by its own full stored addresses, so a memory that only
  shares a name with it stays. A short name (a memo's id, its file name or its path under the index
  root) means the folder's memo only. When the folder has no such memo, the answer is not found,
  which does not say that no other memory has that name. Another memory is erased by its full stored
  address, or by `recall forget` in a terminal when the short name is all it is stored under. While
  the memo is there, a name that another stored memory also has is refused; the names compared are
  the one given, with and without `.md`, and the memo's path under the index root. On PostgreSQL,
  and for a memo no build has read, the memo's full path is refused too while another memory is
  stored or filed under the memo's path under the index root. A call with a refused name, with a
  memo the source policy denies, or with more than 1000 names, memos included, is refused whole,
  before its first write. Under a source policy written on file names, a memo with no stored row is
  refused unless a record of it holds an allowed name, and so is one with an older record from
  before the policy. A memo stored under both its path and its `file://` address goes in one call;
  an address written in any other way, or that only leads to the memo's file through a link, is
  another memory's, and a path typed through a link is refused while a memory is stored at that
  address. A memo that is stored again while it is being erased keeps its file, and the call reports
  itself incomplete. The answer lists a memo as erased only when something stored was; for a memo
  with a file only it says that no stored row was found. [The API reference](docs/API.md) says how
  to look at a memory before erasing it, and lists the limits.
