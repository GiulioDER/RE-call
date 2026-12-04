* `recall image add` remembers image files in the isolated `re-call-multimodal` tenant, behind
  `RECALL_MULTIMODAL_ENABLED=1`. Each original is kept once under its SHA256 digest below the
  `file://` object root, and one row holds its reference and the text supplied with it, never its
  bytes; its vector is the multimodal embedding of image and text together. Unreadable images are
  refused before anything is written, and a lite store refuses the command. Each file has a 30 MiB
  limit and each batch has a 120 MiB limit. Image ingest also refuses when a source policy is
  configured. The default multimodal
  profile is now `voyage-multimodal-3.5-v2`, because images are fitted to Voyage's limits before
  they are sent. `-v1` stays registered, but the tenant accepts only the default profile, so a
  setup that pins `RECALL_MULTIMODAL_EMBED_PROFILE=voyage-multimodal-3.5-v1` is refused at startup
  until the pin is changed to `-v2`, and a multimodal generation built under `-v1` must be rebuilt.
