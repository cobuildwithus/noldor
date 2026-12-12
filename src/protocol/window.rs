//! Bounded TLS record streaming on a full-duplex daemon control stream.

use super::*;

/// Partial frame bytes and write offsets survive a losing select branch. Reads stop
/// exactly at a frame boundary so the same link can immediately switch to Pong or MPC.
#[derive(Default)]
struct CtrlFrameReader {
    bytes: Zeroizing<Vec<u8>>,
}

impl CtrlFrameReader {
    async fn read<R: futures::AsyncRead + Unpin, T: serde::de::DeserializeOwned>(
        &mut self,
        reader: &mut R,
    ) -> Result<T> {
        loop {
            let target = if self.bytes.len() < 4 {
                4
            } else {
                let len = u32::from_be_bytes(self.bytes[..4].try_into()?) as usize;
                if len > MAX_CTRL_MSG_BYTES {
                    bail!("oversize control frame");
                }
                4 + len
            };
            if self.bytes.len() == target {
                let result = bincode::deserialize(&self.bytes[4..])?;
                self.bytes.zeroize();
                return Ok(result);
            }
            let mut chunk = [0; 16384];
            let want = (target - self.bytes.len()).min(chunk.len());
            let n = reader.read(&mut chunk[..want]).await?;
            if n == 0 {
                bail!("unexpected EOF in control frame");
            }
            self.bytes.extend_from_slice(&chunk[..n]);
        }
    }
}

#[derive(Default)]
struct CtrlFrameWriter {
    bytes: Vec<u8>,
    offset: usize,
}

impl CtrlFrameWriter {
    fn queue(&mut self, msg: &ClientMsg) -> Result<()> {
        if !self.bytes.is_empty() {
            bail!("unfinished outbound control frame");
        }
        let len = u32::try_from(bincode::serialized_size(msg)?)?;
        if len as usize > MAX_CTRL_MSG_BYTES {
            bail!("oversize outbound frame");
        }
        self.bytes.extend_from_slice(&len.to_be_bytes());
        bincode::serialize_into(&mut self.bytes, msg)?;
        Ok(())
    }

    async fn flush<W: futures::AsyncWrite + Unpin>(&mut self, writer: &mut W) -> Result<()> {
        while self.offset < self.bytes.len() {
            let n = writer.write(&self.bytes[self.offset..]).await?;
            if n == 0 {
                bail!("control frame write returned zero");
            }
            self.offset += n;
        }
        writer.flush().await?;
        self.bytes.clear();
        self.offset = 0;
        Ok(())
    }
}

pub(super) struct VerifierWindow {
    conn_id: u64,
    turn_id: u64,
    limits: LinkOptions,
    pub(super) consumed: u64,
    pub(super) credited: u64,
    pub(super) bytes: u64,
    last_credit: Instant,
    pub(super) staged: VecDeque<ClientMsg>,
}

impl VerifierWindow {
    pub(super) fn new(conn_id: u64, turn_id: u64, base: u64, limits: LinkOptions) -> Self {
        Self {
            conn_id,
            turn_id,
            limits,
            consumed: base,
            credited: base,
            bytes: 0,
            last_credit: Instant::now(),
            staged: VecDeque::new(),
        }
    }

    pub(super) fn observe(&mut self, ordinal: u64, record: &RawRecord) -> Result<()> {
        if self.consumed.checked_add(1) != Some(ordinal) {
            bail!("out-of-order server record");
        }
        self.consumed = ordinal;
        self.bytes += (5 + record.payload.len()) as u64;
        Ok(())
    }

    pub(super) fn credit_due(&self) -> bool {
        self.consumed > self.credited
            && (self.consumed - self.credited
                >= u64::from(self.limits.streaming_window_records / 2)
                || self.bytes >= u64::from(self.limits.streaming_window_bytes / 2)
                || self.bytes + 16_645 > u64::from(self.limits.streaming_window_bytes)
                || self.last_credit.elapsed() >= Duration::from_secs(30))
    }

    pub(super) fn credit(&mut self) -> ServerMsg {
        let msg = ServerMsg::WindowCredit {
            conn_id: self.conn_id,
            turn_id: self.turn_id,
            consumed_through: self.consumed,
            consumed_wire_bytes: self.bytes,
        };
        self.acknowledge();
        msg
    }
    pub(super) fn acknowledge(&mut self) {
        self.credited = self.consumed;
        self.bytes = 0;
        self.last_credit = Instant::now();
    }

    pub(super) async fn next_record(
        &mut self,
        stream: &mut MuxStream,
        dur: Duration,
    ) -> Result<Option<ClientMsg>> {
        if let Some(msg) = self.staged.pop_front() {
            return Ok(Some(msg));
        }
        if self.consumed == self.credited {
            return recv_ctrl_opt_with_timeout(stream, dur).await;
        }
        let (mut read, mut write) = futures::AsyncReadExt::split(stream);
        let result = {
            let incoming = recv_ctrl_opt_with_timeout(&mut read, dur);
            tokio::pin!(incoming);
            tokio::select! {
                biased;
                msg = &mut incoming => msg,
                _ = tokio::time::sleep(Duration::from_secs(30).saturating_sub(self.last_credit.elapsed())) => {
                    send_ctrl_with_timeout(&mut write, &self.credit(), dur).await?;
                    incoming.await
                }
            }
        };
        read.reunite(write)
            .map_err(|_| anyhow!("unpaired verifier control halves"))?;
        result
    }

    pub(super) async fn wait_pong<R: futures::AsyncRead + Unpin>(
        &mut self,
        stream: &mut R,
        dur: Duration,
    ) -> Result<Option<ClientMsg>> {
        timeout(dur, async {
            let mut next = self.consumed;
            let mut bytes = 0;
            let mut eof = false;
            for staged in &self.staged {
                match staged {
                    ClientMsg::ServerRecord {
                        record,
                        record_ordinal,
                        ..
                    } => {
                        next = *record_ordinal;
                        bytes += 5 + record.payload.len();
                    }
                    ClientMsg::ServerEof { .. } => eof = true,
                    _ => bail!("invalid staged record"),
                }
            }
            loop {
                let Some(msg) = recv_ctrl_opt_with_timeout(stream, dur).await? else {
                    return Ok(None);
                };
                match &msg {
                    ClientMsg::ServerRecord {
                        conn_id,
                        turn_id,
                        record_ordinal,
                        record,
                    } if *conn_id == self.conn_id
                        && *turn_id == self.turn_id
                        && !eof
                        && next.checked_add(1) == Some(*record_ordinal) =>
                    {
                        validate_app_record_bounds(record)?;
                        bytes += 5 + record.payload.len();
                        if self.staged.len() >= self.limits.streaming_window_records as usize
                            || bytes > self.limits.streaming_window_bytes as usize
                        {
                            bail!("WS Pong staging window exceeded");
                        }
                        next = *record_ordinal;
                        self.staged.push_back(msg);
                    }
                    ClientMsg::ServerEof {
                        conn_id,
                        turn_id,
                        after_ordinal,
                    } if !eof
                        && *conn_id == self.conn_id
                        && *turn_id == self.turn_id
                        && *after_ordinal == next =>
                    {
                        eof = true;
                        self.staged.push_back(msg);
                    }
                    ClientMsg::WsSendControl { .. } | ClientMsg::AbortTurn { .. } => {
                        return Ok(Some(msg));
                    }
                    _ => bail!("unexpected control frame during active Pong exchange"),
                }
            }
        })
        .await
        .context("active Pong staging timed out")?
    }

    pub(super) async fn drain<R: futures::AsyncRead + Unpin>(
        &mut self,
        reader: &mut R,
        dur: Duration,
    ) -> Result<()> {
        let mut last = self.consumed;
        let mut records_received: u32 = 0;
        let mut bytes = 0usize;
        let mut eof = false;
        let max_iters = usize::try_from(self.limits.streaming_window_records)
            .unwrap_or(usize::MAX)
            .saturating_add(2);
        for _ in 0..max_iters {
            let msg = match self.staged.pop_front() {
                Some(msg) => msg,
                None => recv_ctrl_with_timeout(reader, dur).await?,
            };
            match msg {
                ClientMsg::ServerRecord {
                    conn_id,
                    turn_id,
                    record_ordinal,
                    record,
                } if !eof
                    && conn_id == self.conn_id
                    && turn_id == self.turn_id
                    && last.checked_add(1) == Some(record_ordinal) =>
                {
                    records_received = records_received.saturating_add(1);
                    if records_received > self.limits.streaming_window_records {
                        bail!("turn drain exceeded record budget");
                    }
                    validate_app_record_bounds(&record)?;
                    bytes += 5 + record.payload.len();
                    if bytes > self.limits.streaming_window_bytes as usize {
                        bail!("turn drain exceeded byte budget");
                    }
                    last = record_ordinal;
                }
                ClientMsg::ServerEof {
                    conn_id,
                    turn_id,
                    after_ordinal,
                } if !eof
                    && conn_id == self.conn_id
                    && turn_id == self.turn_id
                    && after_ordinal == last =>
                {
                    eof = true
                }
                ClientMsg::EndTurnStream {
                    conn_id,
                    turn_id,
                    last_sent_ordinal,
                } if conn_id == self.conn_id
                    && turn_id == self.turn_id
                    && last_sent_ordinal == last =>
                {
                    return Ok(());
                }
                _ => bail!("invalid turn fence or trailing record"),
            }
        }
        bail!("turn drain exceeded record budget")
    }
}

pub(super) struct RelayWindow {
    conn_id: u64,
    turn_id: u64,
    limits: LinkOptions,
    sent: u64,
    consumed: u64,
    in_flight: VecDeque<(u64, RawRecord)>,
    bytes: usize,
    eof: bool,
    reader: CtrlFrameReader,
    writer: CtrlFrameWriter,
    audit_records: Vec<RawRecord>,
    audit_bytes: usize,
    ping_id: u64,
    last_ping_ordinal: u64,
    deferred_read_err: Option<anyhow::Error>,
}

impl RelayWindow {
    pub(super) fn new(conn_id: u64, turn_id: u64, base: u64, limits: LinkOptions) -> Self {
        Self {
            conn_id,
            turn_id,
            limits,
            sent: base,
            consumed: base,
            in_flight: VecDeque::new(),
            bytes: 0,
            eof: false,
            reader: CtrlFrameReader::default(),
            writer: CtrlFrameWriter::default(),
            audit_records: Vec::new(),
            audit_bytes: 0,
            ping_id: 0,
            last_ping_ordinal: base,
            deferred_read_err: None,
        }
    }

    pub(super) fn has_deferred_read_error(&self) -> bool {
        self.deferred_read_err.is_some()
    }

    pub(super) fn saw_upstream_eof(&self) -> bool {
        self.eof
    }

    fn last_on_wire(&self) -> u64 {
        if !self.writer.bytes.is_empty()
            && self.writer.offset < self.writer.bytes.len()
            && !self.eof
        {
            self.sent.saturating_sub(1)
        } else {
            self.sent
        }
    }

    fn consume<R>(
        &mut self,
        through: u64,
        advance: bool,
        pooled: &mut PooledUpstream<R>,
    ) -> Result<u64> {
        let last_on_wire = self.last_on_wire();
        if through > last_on_wire
            || through < self.consumed
            || through > self.sent
            || (advance && through == self.consumed)
        {
            bail!("verifier returned invalid consumed_through");
        }
        let mut count = 0;
        while self.in_flight.front().is_some_and(|(n, _)| *n <= through) {
            let (_, record) = self.in_flight.pop_front().unwrap();
            let size = 5 + record.payload.len();
            self.bytes -= size;
            count += size;
            self.audit_bytes += size;
            if pooled.server_audit_bytes.saturating_add(self.audit_bytes)
                > MAX_SERVER_AUDIT_LOG_BYTES
            {
                pooled.server_audit_overflowed = true;
                self.audit_records.clear();
            } else if !pooled.server_audit_overflowed {
                self.audit_records.push(record);
            }
        }
        self.consumed = through;
        pooled.record_ordinal = through;
        Ok(count as u64)
    }

    #[cfg(test)]
    pub(super) async fn next<
        C: futures::AsyncRead + futures::AsyncWrite + Unpin,
        R: AsyncRead + Unpin,
    >(
        &mut self,
        ctrl: &mut C,
        pooled: &mut PooledUpstream<R>,
        ws: bool,
    ) -> Result<ServerMsg> {
        let (mut read, mut write) = futures::AsyncReadExt::split(ctrl);
        let result = self.next_on_halves(&mut read, &mut write, pooled, ws).await;
        read.reunite(write)
            .map_err(|_| anyhow!("unpaired control halves"))?;
        result
    }

    /// Returns the next release, Ping or terminal error. Credit messages stay internal.
    pub(super) async fn next_on_halves<A, W, R>(
        &mut self,
        read: &mut A,
        write: &mut W,
        pooled: &mut PooledUpstream<R>,
        ws: bool,
    ) -> Result<ServerMsg>
    where
        A: futures::AsyncRead + Unpin,
        W: futures::AsyncWrite + Unpin,
        R: AsyncRead + Unpin,
    {
        loop {
            let pending = !self.writer.bytes.is_empty();
            let max_bytes = self.limits.streaming_window_bytes as usize;
            let can_read = !pending
                && !self.eof
                && self.deferred_read_err.is_none()
                && self.in_flight.len() < self.limits.streaming_window_records as usize
                && self.bytes < max_bytes
                && pooled.unconsumed_server_records.front().is_none_or(|r| {
                    self.in_flight.is_empty() || self.bytes + 5 + r.payload.len() <= max_bytes
                });
            tokio::select! {
                biased;
                msg = self.reader.read(read) => {
                    let mut msg = match msg {
                        Ok(m) => m,
                        Err(ctrl_err) => {
                            if let Some(read_err) = self.deferred_read_err.take() {
                                return Err(read_err.context(format!(
                                    "upstream read failed before verifier control error: {ctrl_err:#}"
                                )));
                            }
                            return Err(ctrl_err);
                        }
                    };
                    let terminal = match &msg {
                        ServerMsg::WindowCredit {conn_id,turn_id,consumed_through,consumed_wire_bytes} if (*conn_id,*turn_id)==(self.conn_id,self.turn_id) => {
                            if self.consume(*consumed_through, true, pooled)? != *consumed_wire_bytes { bail!("incorrect wire byte credit"); }
                            continue;
                        }
                        ServerMsg::ResponseChunk {conn_id,turn_id,first_ordinal,consumed_through,plaintext,is_complete,upstream_closed}
                            if (*conn_id,*turn_id)==(self.conn_id,self.turn_id) => {
                            if *upstream_closed && self.eof && *consumed_through <= self.consumed {
                                bail!("unauthenticated close_notify claim on bare TCP EOF");
                            }
                            if !*is_complete && !*upstream_closed && plaintext.is_empty() {
                                bail!("unexpected empty non-terminal ResponseChunk without plaintext");
                            }
                            if self.consumed.checked_add(1) != Some(*first_ordinal) { bail!("incorrect response chunk ordinal range"); }
                            self.consume(*consumed_through, !plaintext.is_empty() || *upstream_closed || !*is_complete, pooled)?;
                            if !plaintext.is_empty() || *is_complete || *upstream_closed {
                                pooled.push_server_audit_batch(ServerAuditBatch { records: std::mem::take(&mut self.audit_records),
                                    expected_app_data_sha384: sha384_bytes(plaintext), claimed_close_notify: *upstream_closed && (!ws || plaintext.is_empty()) });
                                self.audit_bytes = 0;
                            }
                            *is_complete
                        }
                        ServerMsg::WsTurnPing {conn_id,turn_id,ping_id,at_ordinal,..}
                            if ws
                                && (*conn_id,*turn_id)==(self.conn_id,self.turn_id)
                                && *at_ordinal >= self.consumed
                                && *at_ordinal > self.last_ping_ordinal
                                && *at_ordinal <= self.last_on_wire()
                                && self.ping_id.checked_add(1)==Some(*ping_id) =>
                        {
                            self.ping_id = *ping_id;
                            self.last_ping_ordinal = *at_ordinal;
                            if pending { timeout(UPSTREAM_RECORD_TIMEOUT, self.writer.flush(write)).await.context("control frame flush timed out")??; }
                            false
                        }
                        ServerMsg::Error {conn_id:Some(id),..} if *id == self.conn_id => true,
                        _ => bail!("unexpected message or ordinal in turn stream: {msg:?}"),
                    };
                    if terminal {
                        if pending { timeout(UPSTREAM_RECORD_TIMEOUT, self.writer.flush(write)).await.context("control frame flush timed out")??; }
                        send_ctrl_with_timeout(write, &ClientMsg::EndTurnStream {conn_id:self.conn_id,turn_id:self.turn_id,last_sent_ordinal:self.sent}, UPSTREAM_RECORD_TIMEOUT).await?;
                        // Credited records stay in the audit latch on an error. Only the
                        // unconsumed tail is returned to the upstream's replay queue.
                        pooled.unbatched_observed_server_records = pooled.unbatched_observed_server_records
                            .checked_sub(self.in_flight.len()).context("audit count underflow")?;
                        while let Some((_,record)) = self.in_flight.pop_back() {
                            pooled.unconsumed_server_records.push_front(record);
                        }
                        if let ServerMsg::Error { ref mut message, .. } = msg
                            && let Some(read_err) = self.deferred_read_err.take()
                        {
                            *message = format!("{message} (upstream read error: {read_err:#})");
                        }
                    }
                    return Ok(msg);
                }
                _ = tokio::time::sleep(UPSTREAM_RECORD_TIMEOUT) => bail!("turn streaming timeout"),
                result = self.writer.flush(write), if pending => result?,
                record = pooled.next_server_record(), if can_read => {
                    match record {
                        Ok(Some(record)) => {
                            let size = 5 + record.payload.len();
                            if !self.in_flight.is_empty() && self.bytes + size > max_bytes {
                                pooled.unconsumed_server_records.push_front(record);
                                continue;
                            }
                            self.sent = self.sent.checked_add(1).context("record ordinal overflow")?;
                            let msg = ClientMsg::ServerRecord {
                                conn_id: self.conn_id,
                                turn_id: self.turn_id,
                                record_ordinal: self.sent,
                                record,
                            };
                            self.writer.queue(&msg)?;
                            let ClientMsg::ServerRecord { record, .. } = msg else {
                                unreachable!()
                            };
                            self.bytes += size;
                            self.in_flight.push_back((self.sent,record));
                            pooled.observe_server_record();
                        }
                        Ok(None) => {
                            self.eof = true;
                            self.writer.queue(&ClientMsg::ServerEof {conn_id:self.conn_id,turn_id:self.turn_id,after_ordinal:self.sent})?;
                        }
                        Err(e) => {
                            // [R13-Pr-M1] Order speculative upstream read errors BEHIND all
                            // outstanding records: stop reading, signal EOF after already-sent
                            // records, and allow an already-complete response to finish cleanly
                            // (retiring the broken upstream connection afterward).
                            self.eof = true;
                            self.deferred_read_err = Some(e);
                            self.writer.queue(&ClientMsg::ServerEof {conn_id:self.conn_id,turn_id:self.turn_id,after_ordinal:self.sent})?;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_util::compat::TokioAsyncReadCompatExt;

    #[tokio::test]
    async fn r14_window_speculative_clean_eof_and_post_release_ws_turn_ping() -> Result<()> {
        let options = VerifierConfig::production(false).link_options()?;
        let rec = RawRecord {
            typ: CONTENT_APPLICATION_DATA,
            version: [3, 3],
            payload: vec![0xab; 32],
        };

        // 1. [R14-Pr-M8] Speculative clean TCP EOF after a single record MUST set
        //    `saw_upstream_eof() == true` while leaving `has_deferred_read_error() == false`.
        let wire_one = rec.to_wire();
        let mut pooled_eof = crate::protocol::tests::test_stream_upstream(41, wire_one.as_slice());
        let (a1, b1) = tokio::io::duplex(4096);
        let mut client1 = a1.compat();
        let mut server1 = b1.compat();
        let mut rw1 = RelayWindow::new(41, 1, 0, options);
        let v1 = async {
            let ClientMsg::ServerRecord { record_ordinal: 1, .. } =
                recv_ctrl::<_, ClientMsg>(&mut server1).await?
            else {
                bail!("expected ServerRecord(1)");
            };
            let ClientMsg::ServerEof { after_ordinal: 1, .. } =
                recv_ctrl::<_, ClientMsg>(&mut server1).await?
            else {
                bail!("expected ServerEof(1)");
            };
            send_ctrl(
                &mut server1,
                &ServerMsg::ResponseChunk {
                    conn_id: 41,
                    turn_id: 1,
                    first_ordinal: 1,
                    consumed_through: 1,
                    plaintext: b"ok".to_vec(),
                    is_complete: true,
                    upstream_closed: false,
                },
            )
            .await?;
            let ClientMsg::EndTurnStream { last_sent_ordinal: 1, .. } =
                recv_ctrl::<_, ClientMsg>(&mut server1).await?
            else {
                bail!("expected EndTurnStream(1)");
            };
            Ok::<(), anyhow::Error>(())
        };
        let r1 = async {
            let msg = rw1.next(&mut client1, &mut pooled_eof, true).await?;
            assert!(matches!(msg, ServerMsg::ResponseChunk { is_complete: true, .. }));
            assert!(
                rw1.saw_upstream_eof(),
                "R14-Pr-M8: speculative clean TCP EOF MUST be exposed via saw_upstream_eof()"
            );
            assert!(!rw1.has_deferred_read_error());
            Ok::<(), anyhow::Error>(())
        };
        tokio::try_join!(r1, v1)?;

        // 2. [R14-Pr-M7] `WsTurnPing` arriving immediately AFTER `ResponseChunk` consumed
        //    `at_ordinal == self.consumed` MUST be accepted once, while a duplicate for the same
        //    ordinal or an older ordinal `< self.consumed` MUST still be rejected!
        let wire_two = rec.to_wire().repeat(2);
        let mut pooled_ping = crate::protocol::tests::test_stream_upstream(42, wire_two.as_slice());
        let (a2, b2) = tokio::io::duplex(4096);
        let mut client2 = a2.compat();
        let mut server2 = b2.compat();
        let mut rw2 = RelayWindow::new(42, 1, 0, options);
        let v2 = async {
            let _ = recv_ctrl::<_, ClientMsg>(&mut server2).await?;
            send_ctrl(
                &mut server2,
                &ServerMsg::ResponseChunk {
                    conn_id: 42,
                    turn_id: 1,
                    first_ordinal: 1,
                    consumed_through: 1,
                    plaintext: b"ping-bytes".to_vec(),
                    is_complete: false,
                    upstream_closed: false,
                },
            )
            .await?;
            send_ctrl(
                &mut server2,
                &ServerMsg::WsTurnPing {
                    conn_id: 42,
                    turn_id: 1,
                    ping_id: 1,
                    at_ordinal: 1,
                    payload: b"p1".to_vec(),
                },
            )
            .await?;
            // Duplicate ping for ordinal 1 MUST be rejected!
            send_ctrl(
                &mut server2,
                &ServerMsg::WsTurnPing {
                    conn_id: 42,
                    turn_id: 1,
                    ping_id: 2,
                    at_ordinal: 1,
                    payload: b"p2".to_vec(),
                },
            )
            .await?;
            Ok::<(), anyhow::Error>(())
        };
        let r2 = async {
            let chunk = rw2.next(&mut client2, &mut pooled_ping, true).await?;
            assert!(matches!(chunk, ServerMsg::ResponseChunk { consumed_through: 1, .. }));
            let ping = rw2.next(&mut client2, &mut pooled_ping, true).await?;
            assert!(matches!(ping, ServerMsg::WsTurnPing { ping_id: 1, at_ordinal: 1, .. }));
            assert!(
                rw2.next(&mut client2, &mut pooled_ping, true).await.is_err(),
                "R14-Pr-M7: duplicate WsTurnPing ordinal MUST still be rejected"
            );
            Ok::<(), anyhow::Error>(())
        };
        tokio::try_join!(r2, v2)?;
        Ok(())
    }
}
