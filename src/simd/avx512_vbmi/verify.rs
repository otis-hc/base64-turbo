//! AVX-512 VBMI verification: Kani proofs, the Intel-pseudocode intrinsic
//! models, and the Miri and hardware test suites.

use super::*;

#[cfg(kani)]
mod kani_verification_avx512_vbmi {
    use super::*;
    use crate::simd::refcodec;
    use crate::{Config, STANDARD as TURBO_STANDARD, STANDARD_NO_PAD as TURBO_STANDARD_NO_PAD};

    // Only used inside `#[kani::stub(...)]` paths, which don't count as a use.
    #[allow(unused_imports)]
    use super::intrinsic_models as m;

    // Layer 1, index proofs: a symbolic `len` and an arbitrary iteration, as an
    // induction over every length. Strides are imported from the kernel.
    //
    // Every VBMI tier consumes whole groups, so the state is tracked in groups:
    // after `g` of them the encoder has written `4 * g` characters and the
    // decoder `3 * g` bytes, with no division in any proof.

    use super::super::{
        DEC_GROUP, DEC_LEAD, DEC_MASKED_MIN, DEC_PEEL_MAX, DEC_QUAD_IN, DEC_QUAD_MIN, DEC_QUAD_OUT,
        DEC_SINGLE_MIN, DEC_VEC_IN, DEC_VEC_OUT, ENC_GROUP, ENC_PEEL_MAX, ENC_QUAD_IN,
        ENC_QUAD_MIN, ENC_QUAD_OUT, ENC_SINGLE_MIN, ENC_VEC, ENC_VEC_IN, ENC_VEC_OUT,
        NONTEMPORAL_FLOOR,
    };

    /// Largest slice length; keeps every modeled offset within `isize`.
    const MAX_LEN: usize = isize::MAX as usize;

    /// Width of an unmasked store; the decoder's quad tier overhangs with it.
    const DEC_STORE_WIDE: usize = DEC_VEC_IN;

    /// Groups consumed per iteration of each tier.
    const ENC_QUAD_GROUPS: usize = ENC_QUAD_IN / ENC_GROUP;
    const ENC_SINGLE_GROUPS: usize = ENC_VEC_IN / ENC_GROUP;
    const DEC_QUAD_GROUPS: usize = DEC_QUAD_IN / DEC_GROUP;
    const DEC_SINGLE_GROUPS: usize = DEC_VEC_IN / DEC_GROUP;

    // The group model holds only if every tier consumes whole groups.
    const _: () = assert!(
        ENC_QUAD_IN % ENC_GROUP == 0 && ENC_VEC_IN % ENC_GROUP == 0,
        "every encode tier must consume whole 3-byte groups"
    );
    const _: () = assert!(
        ENC_QUAD_GROUPS * 4 == ENC_QUAD_OUT && ENC_SINGLE_GROUPS * 4 == ENC_VEC_OUT,
        "every encode tier must emit 4 characters per group"
    );
    const _: () = assert!(
        DEC_QUAD_IN % DEC_GROUP == 0 && DEC_VEC_IN % DEC_GROUP == 0,
        "every decode tier must consume whole 4-character groups"
    );
    const _: () = assert!(
        DEC_QUAD_GROUPS * 3 == DEC_QUAD_OUT && DEC_SINGLE_GROUPS * 3 == DEC_VEC_OUT,
        "every decode tier must emit 3 bytes per group"
    );

    fn enc_cap(len: usize, padding: bool) -> usize {
        if padding {
            TURBO_STANDARD.encoded_len(len)
        } else {
            TURBO_STANDARD_NO_PAD.encoded_len(len)
        }
    }

    fn dec_cap(len: usize) -> usize {
        TURBO_STANDARD.decoded_len_estimate(len)
    }

    /// An arbitrary encoder state after whole groups: `(done, dst_off, rem)`.
    fn any_enc_state(len: usize) -> (usize, usize, usize) {
        let g: usize = kani::any();
        kani::assume(g <= MAX_LEN / ENC_GROUP);
        let done = ENC_GROUP * g;
        kani::assume(done <= len);
        (done, 4 * g, len - done)
    }

    /// As [`any_enc_state`], for the decoder: 4 characters in, 3 bytes out.
    fn any_dec_state(len: usize) -> (usize, usize, usize) {
        let g: usize = kani::any();
        kani::assume(g <= MAX_LEN / DEC_GROUP);
        let done = DEC_GROUP * g;
        kani::assume(done <= len);
        (done, 3 * g, len - done)
    }

    // Encoder.

    /// Inductive step for the encoder's quad tier.
    #[kani::proof]
    fn check_vbmi_enc_quad_step() {
        let len: usize = kani::any();
        let padding: bool = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_enc_state(len);
        kani::assume(rem >= ENC_QUAD_MIN); // guard `while rem >= 256`
        let cap = enc_cap(len, padding);

        // Widest accesses: the fourth load and store.
        assert!(
            done + 3 * ENC_VEC_IN + ENC_VEC <= len,
            "quad load leaves input"
        );
        assert!(
            dst_off + 3 * ENC_VEC_OUT + ENC_VEC_OUT <= cap,
            "quad store leaves output"
        );

        // `src += 192`, `dst += 256`, `rem -= 192` lands on the next state.
        assert_eq!(
            dst_off + ENC_QUAD_OUT,
            4 * (done / ENC_GROUP + ENC_QUAD_GROUPS)
        );
        assert!(done + ENC_QUAD_IN <= len);
        assert_eq!(rem - ENC_QUAD_IN, len - (done + ENC_QUAD_IN));
    }

    /// Inductive step for the encoder's single tier.
    #[kani::proof]
    fn check_vbmi_enc_single_step() {
        let len: usize = kani::any();
        let padding: bool = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_enc_state(len);
        kani::assume(rem >= ENC_SINGLE_MIN); // guard `while rem >= 64`
        let cap = enc_cap(len, padding);

        // A plain load reads a whole vector to consume 48 of it.
        assert!(done + ENC_VEC <= len, "single load leaves input");
        assert!(dst_off + ENC_VEC_OUT <= cap, "single store leaves output");

        assert_eq!(
            dst_off + ENC_VEC_OUT,
            4 * (done / ENC_GROUP + ENC_SINGLE_GROUPS)
        );
        assert!(done + ENC_VEC_IN <= len);
        assert_eq!(rem - ENC_VEC_IN, len - (done + ENC_VEC_IN));
    }

    /// Inductive step for the encoder's masked tier. Masked accesses touch only
    /// `take` bytes in and `out` bytes out.
    #[kani::proof]
    fn check_vbmi_enc_masked_step() {
        let len: usize = kani::any();
        let padding: bool = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_enc_state(len);
        // Guard `while rem >= 3`, entered only once the single tier has stopped.
        kani::assume(rem >= ENC_GROUP && rem < ENC_SINGLE_MIN);
        let cap = enc_cap(len, padding);

        let take = (rem - rem % ENC_GROUP).min(ENC_VEC_IN);
        let out = take / ENC_GROUP * 4;

        // `u64::MAX >> (64 - n)` is defined and non-empty only for these ranges.
        assert!(
            (ENC_GROUP..=ENC_VEC_IN).contains(&take),
            "load mask shift out of range"
        );
        assert!(
            (4..=ENC_VEC_OUT).contains(&out),
            "store mask shift out of range"
        );

        assert!(done + take <= len, "masked load leaves input");
        assert!(dst_off + out <= cap, "masked store leaves output");

        // Whole groups only, so the invariant survives the step.
        assert_eq!(take % ENC_GROUP, 0);
        assert_eq!(dst_off + out, 4 * ((done + take) / ENC_GROUP));
    }

    /// The masked tier makes progress and runs at most twice.
    #[kani::proof]
    fn check_vbmi_enc_masked_terminates() {
        let rem: usize = kani::any();
        kani::assume(rem >= ENC_GROUP && rem < ENC_SINGLE_MIN);

        let take1 = (rem - rem % ENC_GROUP).min(ENC_VEC_IN);
        assert!(take1 >= ENC_GROUP, "first pass makes no progress");
        let rem1 = rem - take1;

        if rem1 >= ENC_GROUP {
            let take2 = (rem1 - rem1 % ENC_GROUP).min(ENC_VEC_IN);
            assert!(take2 >= ENC_GROUP, "second pass makes no progress");
            assert!(rem1 - take2 < ENC_GROUP, "a third pass would be needed");
        }
    }

    /// Exit case: only a final partial group is left, and prefix plus tail is
    /// exactly the encoded length.
    #[kani::proof]
    fn check_vbmi_enc_tail_handoff() {
        let len: usize = kani::any();
        let padding: bool = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_enc_state(len);
        kani::assume(rem < ENC_GROUP); // every loop has exited

        assert_eq!(
            dst_off + enc_cap(rem, padding),
            enc_cap(len, padding),
            "prefix + tail must equal encoded length"
        );
        assert_eq!(done + rem, len);
    }

    /// The encoder's streaming alignment peel: the masked step again, but under
    /// `rem >= NONTEMPORAL_FLOOR` rather than [`check_vbmi_enc_masked_step`]'s
    /// `rem < ENC_SINGLE_MIN`. The address is arbitrary but for the kernel's
    /// `dst % 4 == 0` gate.
    #[kani::proof]
    fn check_vbmi_enc_stream_peel() {
        let len: usize = kani::any();
        let padding: bool = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_enc_state(len);
        kani::assume(rem >= NONTEMPORAL_FLOOR); // gate `if rem >= NONTEMPORAL_FLOOR`
        let cap = enc_cap(len, padding);

        let addr: usize = kani::any();
        kani::assume(addr % 4 == 0); // gate `dst.addr().is_multiple_of(4)`
        // No allocation wraps the address space.
        kani::assume(addr <= usize::MAX - ENC_VEC);

        let head = (ENC_VEC - (addr & (ENC_VEC - 1))) & (ENC_VEC - 1);
        let take = head / 4 * ENC_GROUP;

        assert_eq!(
            (addr + head) % ENC_VEC,
            0,
            "peel misses the 64-byte boundary"
        );
        assert_eq!(head % 4, 0, "peel is not a whole number of groups");
        assert!(head <= ENC_VEC - 4, "peel needs more than one masked step");
        assert!(
            take <= ENC_PEEL_MAX,
            "peel exceeds its documented worst case"
        );

        if head > 0 {
            assert!(
                (ENC_GROUP..=ENC_VEC_IN).contains(&take),
                "load mask shift out of range"
            );
            assert!(
                (4..=ENC_VEC_OUT).contains(&head),
                "store mask shift out of range"
            );
            assert!(done + take <= len, "peel load leaves input");
            assert!(dst_off + head <= cap, "peel store leaves output");
            assert_eq!(take % ENC_GROUP, 0);
            assert_eq!(dst_off + head, 4 * ((done + take) / ENC_GROUP));
        }

        // The loop the peel exists for must still be entered.
        assert!(
            rem - take >= ENC_QUAD_MIN,
            "peel starved the streaming loop"
        );
    }

    /// Inductive step for the encoder's streaming tier, carrying alignment.
    #[kani::proof]
    fn check_vbmi_enc_stream_step() {
        let len: usize = kani::any();
        let padding: bool = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_enc_state(len);
        kani::assume(rem >= ENC_QUAD_MIN);
        let cap = enc_cap(len, padding);

        let addr: usize = kani::any();
        kani::assume(addr % ENC_VEC == 0); // the loop's own re-tested guard
        kani::assume(addr <= usize::MAX - ENC_QUAD_OUT);

        assert!(
            done + 3 * ENC_VEC_IN + ENC_VEC <= len,
            "stream load leaves input"
        );
        assert!(dst_off + ENC_QUAD_OUT <= cap, "stream store leaves output");
        assert_eq!(ENC_QUAD_OUT % ENC_VEC, 0);
        assert_eq!(
            (addr + ENC_QUAD_OUT) % ENC_VEC,
            0,
            "stream step loses alignment"
        );
    }

    // Decoder.

    /// Inductive step for the decoder's quad tier.
    #[kani::proof]
    fn check_vbmi_dec_quad_step() {
        let len: usize = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_dec_state(len);
        kani::assume(rem >= DEC_QUAD_MIN); // guard `while rem >= 260`
        let cap = dec_cap(len);

        assert!(
            done + 3 * DEC_VEC_IN + DEC_VEC_IN <= len,
            "quad load leaves input"
        );

        // The third unmasked store reaches furthest; the masked fourth ends at 192.
        assert!(
            dst_off + 2 * DEC_VEC_OUT + DEC_STORE_WIDE <= cap,
            "quad unmasked store overhang leaves output"
        );
        assert!(
            dst_off + DEC_QUAD_OUT <= cap,
            "quad masked store leaves output"
        );

        assert_eq!(
            dst_off + DEC_QUAD_OUT,
            3 * (done / DEC_GROUP + DEC_QUAD_GROUPS)
        );
        assert!(done + DEC_QUAD_IN <= len);
        assert_eq!(rem - DEC_QUAD_IN, len - (done + DEC_QUAD_IN));
    }

    /// Inductive step for the decoder's single tier.
    #[kani::proof]
    fn check_vbmi_dec_single_step() {
        let len: usize = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_dec_state(len);
        kani::assume(rem >= DEC_SINGLE_MIN); // guard `while rem >= 68`
        let cap = dec_cap(len);

        assert!(done + DEC_VEC_IN <= len, "single load leaves input");
        assert!(dst_off + DEC_VEC_OUT <= cap, "single store leaves output");

        assert_eq!(
            dst_off + DEC_VEC_OUT,
            3 * (done / DEC_GROUP + DEC_SINGLE_GROUPS)
        );
        assert!(done + DEC_VEC_IN <= len);
        assert_eq!(rem - DEC_VEC_IN, len - (done + DEC_VEC_IN));
    }

    /// Inductive step for the decoder's masked tier.
    #[kani::proof]
    fn check_vbmi_dec_masked_step() {
        let len: usize = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_dec_state(len);
        // Guard `if rem >= 8`, entered only once the single tier has stopped.
        kani::assume(rem >= DEC_MASKED_MIN && rem < DEC_SINGLE_MIN);
        let cap = dec_cap(len);

        let take = (rem - DEC_LEAD) & !(DEC_GROUP - 1);
        let out = take / DEC_GROUP * 3;

        assert!(
            (DEC_GROUP..=DEC_VEC_IN).contains(&take),
            "load mask shift out of range"
        );
        assert!(
            (3..=DEC_VEC_OUT).contains(&out),
            "store mask shift out of range"
        );

        assert!(done + take <= len, "masked load leaves input");
        assert!(dst_off + out <= cap, "masked store leaves output");

        assert_eq!(take % DEC_GROUP, 0);
        assert_eq!(dst_off + out, 3 * ((done + take) / DEC_GROUP));
    }

    /// Every decode tier leaves at least [`DEC_LEAD`] characters, so the final
    /// group, the only one that may be padded, never reaches a vector tier.
    #[kani::proof]
    fn check_vbmi_dec_tail_slack() {
        let rem: usize = kani::any();
        kani::assume(rem <= MAX_LEN);

        if rem >= DEC_QUAD_MIN {
            assert!(
                rem - DEC_QUAD_IN >= DEC_LEAD,
                "quad tier ate the last group"
            );
        }
        if rem >= DEC_SINGLE_MIN {
            assert!(
                rem - DEC_VEC_IN >= DEC_LEAD,
                "single tier ate the last group"
            );
        }
        if rem >= DEC_MASKED_MIN {
            let take = (rem - DEC_LEAD) & !(DEC_GROUP - 1);
            let left = rem - take;
            assert!(take >= DEC_GROUP, "masked tier makes no progress");
            assert!(left >= DEC_LEAD, "masked tier ate the last group");
            // Hence an `if` in the kernel, not a `while`.
            assert!(left < DEC_MASKED_MIN, "masked tier would run again");
        }
    }

    /// The decoder's streaming alignment peel. Proves that
    ///
    /// 1. every chunk is a legal masked step under `rem >= NONTEMPORAL_FLOOR`;
    /// 2. both loops terminate;
    /// 3. the chunk loop's `rem >= DEC_QUAD_MIN` never stops it early, which
    ///    would leave `dst` unaligned and skip the streaming loop.
    ///
    /// The unwind bound is one more than either loop can take, so a longer
    /// loop fails the unwinding assertion instead of verifying a truncation.
    #[kani::proof]
    #[kani::unwind(6)]
    fn check_vbmi_dec_stream_peel() {
        let len: usize = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_dec_state(len);
        kani::assume(rem >= NONTEMPORAL_FLOOR); // gate `if rem >= NONTEMPORAL_FLOOR`
        let cap = dec_cap(len);

        // Any non-wrapping address: 3 is coprime with 64.
        let addr: usize = kani::any();
        kani::assume(addr <= usize::MAX - 3 * DEC_VEC_IN);

        let mut head = (DEC_VEC_IN - (addr & (DEC_VEC_IN - 1))) & (DEC_VEC_IN - 1);
        while head % 3 != 0 {
            head += DEC_VEC_IN;
        }
        assert_eq!(
            (addr + head) % DEC_VEC_IN,
            0,
            "peel misses the 64-byte boundary"
        );
        assert_eq!(head % 3, 0, "peel is not a whole number of groups");
        assert!(
            head < 3 * DEC_VEC_IN,
            "peel exceeds three vectors of output"
        );

        let chars = head / 3 * DEC_GROUP;
        assert_eq!(chars % DEC_GROUP, 0);
        assert!(
            chars <= DEC_PEEL_MAX,
            "peel exceeds its documented worst case"
        );

        let mut left = chars;
        let mut d = done;
        let mut o = dst_off;
        while left > 0 {
            assert!(
                rem - (chars - left) >= DEC_QUAD_MIN,
                "peel would stop early, leaving dst unaligned"
            );

            let take = if left < DEC_VEC_IN { left } else { DEC_VEC_IN };
            let out = take / DEC_GROUP * 3;

            assert!(
                (DEC_GROUP..=DEC_VEC_IN).contains(&take),
                "load mask shift out of range"
            );
            assert!(
                (3..=DEC_VEC_OUT).contains(&out),
                "store mask shift out of range"
            );
            assert!(d + take <= len, "peel load leaves input");
            assert!(o + out <= cap, "peel store leaves output");
            assert_eq!(o + out, 3 * ((d + take) / DEC_GROUP));

            d += take;
            o += out;
            left -= take;
        }

        assert_eq!(o, dst_off + head, "peel wrote something other than `head`");
        assert_eq!(d, done + chars);
        assert!(
            rem - chars >= DEC_QUAD_MIN,
            "peel starved the streaming loop"
        );
    }

    /// Inductive step for the decoder's streaming tier: three whole stores
    /// covering exactly one iteration, with no overhang.
    #[kani::proof]
    fn check_vbmi_dec_stream_step() {
        let len: usize = kani::any();
        kani::assume(len <= MAX_LEN);

        let (done, dst_off, rem) = any_dec_state(len);
        kani::assume(rem >= DEC_QUAD_MIN);
        let cap = dec_cap(len);

        let addr: usize = kani::any();
        kani::assume(addr % DEC_VEC_IN == 0); // the loop's own re-tested guard
        kani::assume(addr <= usize::MAX - DEC_QUAD_OUT);

        assert!(
            done + 3 * DEC_VEC_IN + DEC_VEC_IN <= len,
            "stream load leaves input"
        );
        assert_eq!(
            3 * DEC_VEC_IN,
            DEC_QUAD_OUT,
            "three whole stores must be exactly one iteration of output"
        );
        assert!(dst_off + DEC_QUAD_OUT <= cap, "stream store leaves output");
        assert_eq!(
            (addr + DEC_QUAD_OUT) % DEC_VEC_IN,
            0,
            "stream step loses alignment"
        );

        assert_eq!(
            dst_off + DEC_QUAD_OUT,
            3 * (done / DEC_GROUP + DEC_QUAD_GROUPS)
        );
        assert!(done + DEC_QUAD_IN <= len);
        assert_eq!(rem - DEC_QUAD_IN, len - (done + DEC_QUAD_IN));
    }

    // Layer 2, kernel proofs: the real code over symbolic bytes, against the
    // `refcodec` oracle. Each tier is reached once; buffers are the exact
    // public-API capacities. The quad tiers are out of CBMC's reach (see the
    // README); they repeat the single-vector body at Layer 1's offsets.

    /// One single-tier vector (48 bytes), one masked vector (15 bytes), and a
    /// 1-byte scalar tail — every encode tier below the quad, in one harness.
    const ENC_KERNEL_LEN: usize = 64;
    /// One single-tier vector (64 characters) and a 4-character scalar tail.
    const DEC_KERNEL_LEN: usize = 68;
    /// One masked vector (8 characters) and a 4-character scalar tail.
    const DEC_MASKED_KERNEL_LEN: usize = 12;
    /// One full masked encode vector, whose 64 characters then decode through
    /// one masked decode vector plus a scalar group.
    const ROUNDTRIP_LEN: usize = 48;

    // A length below its tier's threshold would only verify scalar.
    const _: () = assert!(
        ENC_KERNEL_LEN >= ENC_SINGLE_MIN
            && ENC_KERNEL_LEN < ENC_QUAD_MIN
            && ENC_KERNEL_LEN - ENC_VEC_IN >= ENC_GROUP
            && ENC_KERNEL_LEN % ENC_GROUP != 0,
        "ENC_KERNEL_LEN must run a single-tier vector, then a masked vector, \
         then leave a partial group for scalar"
    );
    const _: () = assert!(
        DEC_KERNEL_LEN >= DEC_SINGLE_MIN
            && DEC_KERNEL_LEN < DEC_QUAD_MIN
            && DEC_KERNEL_LEN % DEC_GROUP == 0,
        "DEC_KERNEL_LEN must run a single-tier vector and still be decodable"
    );
    const _: () = assert!(
        DEC_MASKED_KERNEL_LEN >= DEC_MASKED_MIN
            && DEC_MASKED_KERNEL_LEN < DEC_SINGLE_MIN
            && DEC_MASKED_KERNEL_LEN % DEC_GROUP == 0,
        "DEC_MASKED_KERNEL_LEN must run the masked tier and still be decodable"
    );
    const _: () = assert!(
        ROUNDTRIP_LEN < ENC_SINGLE_MIN && ROUNDTRIP_LEN % ENC_GROUP == 0,
        "ROUNDTRIP_LEN must be a whole number of groups in the masked tier"
    );

    const ENC_KERNEL_CAP: usize = TURBO_STANDARD.encoded_len(ENC_KERNEL_LEN);
    const DEC_KERNEL_CAP: usize = TURBO_STANDARD.decoded_len_estimate(DEC_KERNEL_LEN);
    const DEC_MASKED_KERNEL_CAP: usize = TURBO_STANDARD.decoded_len_estimate(DEC_MASKED_KERNEL_LEN);
    const ROUNDTRIP_ENC_CAP: usize = TURBO_STANDARD.encoded_len(ROUNDTRIP_LEN);
    const ROUNDTRIP_DEC_CAP: usize = TURBO_STANDARD.decoded_len_estimate(ROUNDTRIP_ENC_CAP);

    /// The encoder agrees with [`refcodec`] on every input of [`ENC_KERNEL_LEN`] bytes.
    fn encode_matches_ref(url_safe: bool) {
        let alphabet = crate::alphabet::builtin(url_safe);
        let config = Config {
            alphabet,
            padding: true,
        };
        let input: [u8; ENC_KERNEL_LEN] = kani::any();

        let mut vbmi_out = [0u8; ENC_KERNEL_CAP];
        let mut ref_out = [0u8; ENC_KERNEL_CAP];

        unsafe { encode_slice_avx512_vbmi(&config, &input, &mut vbmi_out) };
        refcodec::encode(alphabet, &input, &mut ref_out);

        assert_eq!(vbmi_out, ref_out, "kernel disagrees with RFC 4648");
    }

    /// The decoder agrees with [`refcodec`] on every `N`-character input,
    /// rejections included (bytes `>= 0x80`, which alias into the 128-entry
    /// table, among them). Error variants are not compared: the vector path
    /// reports characters before the tail sees the length.
    fn decode_matches_ref<const N: usize, const CAP: usize>() {
        let alphabet = crate::alphabet::builtin(kani::any());
        let config = Config {
            alphabet,
            padding: true,
        };
        let input: [u8; N] = kani::any();

        let mut vbmi_out = [0u8; CAP];
        let mut ref_out = [0u8; CAP];

        let vbmi = unsafe { decode_slice_avx512_vbmi(&config, &input, &mut vbmi_out) };
        match refcodec::decode(alphabet, &input, &mut ref_out) {
            Ok(n) => {
                assert_eq!(vbmi, Ok(n), "kernel rejected a valid encoding");
                assert_eq!(&vbmi_out[..n], &ref_out[..n], "kernel decoded differently");
            }
            Err(_) => assert!(vbmi.is_err(), "kernel accepted an invalid encoding"),
        }
    }

    /// `decode(encode(x)) == x` over every input of [`ROUNDTRIP_LEN`] bytes.
    ///
    /// Not in `verification.yml`: carrying the encoder's symbolic output
    /// through the decoder is far costlier than the `matches_ref` harnesses,
    /// which are also stronger. Run by hand when either kernel changes shape.
    fn roundtrip() {
        let config = Config {
            alphabet: crate::alphabet::builtin(false),
            padding: true,
        };
        let input: [u8; ROUNDTRIP_LEN] = kani::any();

        let mut enc_buf = [0u8; ROUNDTRIP_ENC_CAP];
        let mut dec_buf = [0u8; ROUNDTRIP_DEC_CAP];

        unsafe {
            encode_slice_avx512_vbmi(&config, &input, &mut enc_buf);
            let dec_len = decode_slice_avx512_vbmi(&config, &enc_buf, &mut dec_buf)
                .expect("valid encoding failed to decode");
            assert_eq!(dec_len, ROUNDTRIP_LEN);
            assert_eq!(&dec_buf[..dec_len], &input, "roundtrip mismatch");
        }
    }

    /// A Kani proof with every intrinsic the kernels use replaced by its model.
    macro_rules! kernel_proof {
        ($(#[$attr:meta])* fn $name:ident() $body:block) => {
            $(#[$attr])*
            #[kani::proof]
            #[kani::stub(_mm512_permutexvar_epi8, m::permutexvar_epi8_model)]
            #[kani::stub(_mm512_permutex2var_epi8, m::permutex2var_epi8_model)]
            #[kani::stub(_mm512_multishift_epi64_epi8, m::multishift_epi64_epi8_model)]
            #[kani::stub(_mm512_maddubs_epi16, m::maddubs_epi16_model)]
            #[kani::stub(_mm512_madd_epi16, m::madd_epi16_model)]
            #[kani::stub(_mm512_ternarylogic_epi32, m::ternarylogic_epi32_model)]
            #[kani::stub(_mm512_movepi8_mask, m::movepi8_mask_model)]
            #[kani::stub(_mm512_mask_loadu_epi8, m::mask_loadu_epi8_model)]
            #[kani::stub(_mm512_maskz_loadu_epi8, m::maskz_loadu_epi8_model)]
            #[kani::stub(_mm512_mask_storeu_epi8, m::mask_storeu_epi8_model)]
            fn $name() $body
        };
    }

    kernel_proof! { fn check_vbmi_encode_matches_ref_standard() { encode_matches_ref(false); } }
    kernel_proof! { fn check_vbmi_encode_matches_ref_url_safe() { encode_matches_ref(true); } }
    kernel_proof! { fn check_vbmi_decode_matches_ref() { decode_matches_ref::<DEC_KERNEL_LEN, DEC_KERNEL_CAP>(); } }
    kernel_proof! {
        fn check_vbmi_decode_matches_ref_masked() {
            decode_matches_ref::<DEC_MASKED_KERNEL_LEN, DEC_MASKED_KERNEL_CAP>();
        }
    }
    kernel_proof! { fn check_vbmi_roundtrip_standard() { roundtrip(); } }
}

#[allow(dead_code)]
#[allow(non_snake_case)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::missing_const_for_fn,
    clippy::missing_transmute_annotations,
    clippy::needless_late_init,
    clippy::needless_range_loop
)]
pub(super) mod intrinsic_models {
    use super::*;
    use std::mem::transmute;

    // NOTE: scaffolding, not from Intel. Reads bit `n` of a little-endian byte
    // vector, for the places the pseudocode indexes a single bit.
    fn bit(v: &[u8; 64], n: usize) -> u8 {
        (v[n / 8] >> (n % 8)) & 1
    }

    // NOTE: scaffolding, not from Intel. The `Saturate16` helper the pseudocode
    // calls by name.
    fn Saturate16(x: i32) -> i16 {
        x.clamp(-32768, 32767) as i16
    }

    // STUB: _mm512_permutexvar_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_permutexvar_epi8
    pub(in crate::simd::avx512_vbmi) unsafe fn permutexvar_epi8_model(
        idx: __m512i,
        a: __m512i,
    ) -> __m512i {
        let idx: [u8; 64] = unsafe { transmute(idx) };
        let a: [u8; 64] = unsafe { transmute(a) };
        let mut dst = [0u8; 64];

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	id := idx[i+5:i]*8
            let id = usize::from(idx[i / 8] & 0x3F) * 8;
            // 	dst[i+7:i] := a[id+7:id]
            dst[i / 8] = a[id / 8];
        }
        // ENDFOR
        // dst[MAX:512] := 0
        // NOTE: `__m512i` is exactly 512 bits; there is nothing above to zero.

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_permutex2var_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_permutex2var_epi8
    pub(in crate::simd::avx512_vbmi) unsafe fn permutex2var_epi8_model(
        a: __m512i,
        idx: __m512i,
        b: __m512i,
    ) -> __m512i {
        let a: [u8; 64] = unsafe { transmute(a) };
        let idx: [u8; 64] = unsafe { transmute(idx) };
        let b: [u8; 64] = unsafe { transmute(b) };
        let mut dst = [0u8; 64];

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	off := 8*idx[i+5:i]
            let off = 8 * usize::from(idx[i / 8] & 0x3F);
            // 	dst[i+7:i] := idx[i+6] ? b[off+7:off] : a[off+7:off]
            dst[i / 8] = if bit(&idx, i + 6) == 1 {
                b[off / 8]
            } else {
                a[off / 8]
            };
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_multishift_epi64_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_multishift_epi64_epi8
    pub(in crate::simd::avx512_vbmi) unsafe fn multishift_epi64_epi8_model(
        a: __m512i,
        b: __m512i,
    ) -> __m512i {
        let a: [u8; 64] = unsafe { transmute(a) };
        let b: [u8; 64] = unsafe { transmute(b) };
        let mut dst = [0u8; 64];

        // FOR i := 0 to 7
        for i in 0..8 {
            // 	q := i * 64
            let q = i * 64;
            // 	FOR j := 0 to 7
            for j in 0..8 {
                // 		tmp8 := 0
                let mut tmp8: u8 = 0;
                // 		ctrl := a[q+j*8+7:q+j*8] & 63
                let ctrl = usize::from(a[(q + j * 8) / 8]) & 63;
                // 		FOR l := 0 to 7
                for l in 0..8 {
                    // 			tmp8[l] := b[q+((ctrl+l) & 63)]
                    tmp8 |= bit(&b, q + ((ctrl + l) & 63)) << l;
                }
                // 		ENDFOR
                // 		dst[q+j*8+7:q+j*8] := tmp8[7:0]
                dst[(q + j * 8) / 8] = tmp8;
            }
            // 	ENDFOR
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_maddubs_epi16
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_maddubs_epi16
    pub(in crate::simd::avx512_vbmi) unsafe fn maddubs_epi16_model(
        a: __m512i,
        b: __m512i,
    ) -> __m512i {
        // NOTE: `a` holds unsigned bytes, `b` signed ones.
        let a: [u8; 64] = unsafe { transmute(a) };
        let b: [i8; 64] = unsafe { transmute(b) };
        let mut dst = [0i16; 32];

        // FOR j := 0 to 31
        for j in 0..32 {
            // 	i := j*16
            let i = j * 16;
            // 	dst[i+15:i] := Saturate16( a[i+15:i+8]*b[i+15:i+8] + a[i+7:i]*b[i+7:i] )
            dst[i / 16] = Saturate16(
                i32::from(a[(i + 8) / 8]) * i32::from(b[(i + 8) / 8])
                    + i32::from(a[i / 8]) * i32::from(b[i / 8]),
            );
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_madd_epi16
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_madd_epi16
    pub(in crate::simd::avx512_vbmi) unsafe fn madd_epi16_model(a: __m512i, b: __m512i) -> __m512i {
        let a: [i16; 32] = unsafe { transmute(a) };
        let b: [i16; 32] = unsafe { transmute(b) };
        let mut dst = [0i32; 16];

        // FOR j := 0 to 15
        for j in 0..16 {
            // 	i := j*32
            let i = j * 32;
            // 	dst[i+31:i] := SignExtend32(a[i+31:i+16]*b[i+31:i+16]) + SignExtend32(a[i+15:i]*b[i+15:i])
            // NOTE: an i16*i16 product *is* its own sign-extended 32-bit value;
            // the sum is `wrapping` because it lands in a 32-bit destination,
            // which the two extreme products can overflow.
            dst[i / 32] = (i32::from(a[(i + 16) / 16]) * i32::from(b[(i + 16) / 16]))
                .wrapping_add(i32::from(a[i / 16]) * i32::from(b[i / 16]));
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_ternarylogic_epi32
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_ternarylogic_epi32
    //
    // NOTE: this is the one entry whose pseudocode the guide does not print in
    // full. `TernaryOP` is a 256-arm `CASE` and Intel elides arms 2..=253 behind
    // a literal `// ...`, so a line-for-line transcription is not available and
    // the definition below is reconstructed. It is the standard truth-table
    // encoding: arm `n` returns bit `(a<<2)|(b<<1)|c` of `n`. The four arms
    // Intel does print are quoted verbatim and are checked against this
    // reconstruction by `ternarylogic_matches_intels_printed_cases`.
    //
    // DEFINE TernaryOP(imm8, a, b, c) {
    // 	CASE imm8[7:0] OF
    // 	0: dst[0] := 0                   // imm8[7:0] := 0
    // 	1: dst[0] := NOT (a OR b OR c)   // imm8[7:0] := NOT (_MM_TERNLOG_A OR _MM_TERNLOG_B OR _MM_TERNLOG_C)
    // 	// ...
    // 	254: dst[0] := a OR b OR c       // imm8[7:0] := _MM_TERNLOG_A OR _MM_TERNLOG_B OR _MM_TERNLOG_C
    // 	255: dst[0] := 1                 // imm8[7:0] := 1
    // 	ESAC
    // }
    pub(in crate::simd::avx512_vbmi) fn TernaryOP(imm8: i32, a: u32, b: u32, c: u32) -> u32 {
        ((imm8 as u32) >> ((a << 2) | (b << 1) | c)) & 1
    }

    pub(in crate::simd::avx512_vbmi) unsafe fn ternarylogic_epi32_model<const IMM8: i32>(
        a: __m512i,
        b: __m512i,
        c: __m512i,
    ) -> __m512i {
        let a: [u32; 16] = unsafe { transmute(a) };
        let b: [u32; 16] = unsafe { transmute(b) };
        let c: [u32; 16] = unsafe { transmute(c) };
        let mut dst = [0u32; 16];

        // imm8[7:0] = LogicExp(_MM_TERNLOG_A, _MM_TERNLOG_B, _MM_TERNLOG_C)
        let imm8 = IMM8;

        // FOR j := 0 to 15
        for j in 0..16 {
            // 	i := j*32
            let i = j * 32;
            // 	FOR h := 0 to 31
            for h in 0..32 {
                // 		dst[i+h] := TernaryOP(imm8[7:0], a[i+h], b[i+h], c[i+h])
                dst[i / 32] |= TernaryOP(
                    imm8 & 0xFF,
                    (a[i / 32] >> h) & 1,
                    (b[i / 32] >> h) & 1,
                    (c[i / 32] >> h) & 1,
                ) << h;
            }
            // 	ENDFOR
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_movepi8_mask
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_movepi8_mask
    pub(in crate::simd::avx512_vbmi) unsafe fn movepi8_mask_model(a: __m512i) -> u64 {
        let a: [u8; 64] = unsafe { transmute(a) };
        let mut k = 0u64;

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF a[i+7]
            if bit(&a, i + 7) == 1 {
                // 		k[j] := 1
                k |= 1u64 << j;
            // 	ELSE
            } else {
                // 		k[j] := 0
                k &= !(1u64 << j);
            }
            // 	FI
        }
        // ENDFOR
        // k[MAX:64] := 0

        k
    }

    // STUB: _mm512_mask_loadu_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_mask_loadu_epi8
    pub(in crate::simd::avx512_vbmi) unsafe fn mask_loadu_epi8_model(
        src: __m512i,
        k: u64,
        mem_addr: *const i8,
    ) -> __m512i {
        let src: [u8; 64] = unsafe { transmute(src) };
        let mut dst = [0u8; 64];

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF k[j]
            if (k >> j) & 1 == 1 {
                // 		dst[i+7:i] := MEM[mem_addr+i+7:mem_addr+i]
                dst[i / 8] = unsafe { mem_addr.add(i / 8).read_unaligned() }.cast_unsigned();
            // 	ELSE
            } else {
                // 		dst[i+7:i] := src[i+7:i]
                dst[i / 8] = src[i / 8];
            }
            // 	FI
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_maskz_loadu_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_maskz_loadu_epi8
    //
    // NOTE: as `mask_loadu_epi8_model`, the masked-off lanes are never read.
    pub(in crate::simd::avx512_vbmi) unsafe fn maskz_loadu_epi8_model(
        k: u64,
        mem_addr: *const i8,
    ) -> __m512i {
        let mut dst = [0u8; 64];

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF k[j]
            if (k >> j) & 1 == 1 {
                // 		dst[i+7:i] := MEM[mem_addr+i+7:mem_addr+i]
                dst[i / 8] = unsafe { mem_addr.add(i / 8).read_unaligned() }.cast_unsigned();
            // 	ELSE
            } else {
                // 		dst[i+7:i] := 0
                dst[i / 8] = 0;
            }
            // 	FI
        }
        // ENDFOR
        // dst[MAX:512] := 0

        unsafe { transmute(dst) }
    }

    // STUB: _mm512_mask_storeu_epi8
    // REFERENCE: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm512_mask_storeu_epi8
    //
    // NOTE: as `mask_loadu_epi8_model`, the masked-off lanes are never written.
    pub(in crate::simd::avx512_vbmi) unsafe fn mask_storeu_epi8_model(
        mem_addr: *mut i8,
        k: u64,
        a: __m512i,
    ) {
        let a: [u8; 64] = unsafe { transmute(a) };

        // FOR j := 0 to 63
        for j in 0..64 {
            // 	i := j*8
            let i = j * 8;
            // 	IF k[j]
            if (k >> j) & 1 == 1 {
                // 		MEM[mem_addr+i+7:mem_addr+i] := a[i+7:i]
                unsafe { mem_addr.add(i / 8).write_unaligned(a[i / 8].cast_signed()) };
            }
            // 	FI
        }
        // ENDFOR
    }
}

/// The one reconstruction in [`intrinsic_models`] — `TernaryOP`, whose 256-arm
/// `CASE` the Intel guide abbreviates — checked against the four arms the guide
/// does print, over every combination of the three input bits.
#[cfg(test)]
mod ternarylogic_reconstruction {
    use super::intrinsic_models::TernaryOP;

    #[test]
    fn ternarylogic_matches_intels_printed_cases() {
        for a in 0..2u32 {
            for b in 0..2u32 {
                for c in 0..2u32 {
                    // 0: dst[0] := 0
                    assert_eq!(TernaryOP(0, a, b, c), 0, "case 0 at {a}{b}{c}");
                    // 1: dst[0] := NOT (a OR b OR c)
                    assert_eq!(
                        TernaryOP(1, a, b, c),
                        1 - (a | b | c),
                        "case 1 at {a}{b}{c}"
                    );
                    // 254: dst[0] := a OR b OR c
                    assert_eq!(TernaryOP(254, a, b, c), a | b | c, "case 254 at {a}{b}{c}");
                    // 255: dst[0] := 1
                    assert_eq!(TernaryOP(255, a, b, c), 1, "case 255 at {a}{b}{c}");
                }
            }
        }
    }
}

/// Every model in [`intrinsic_models`] against the real instruction. Skips
/// without VBMI; the `simd-avx512-vbmi` CI job greps for that skip message.
#[cfg(all(test, not(miri)))]
mod avx512_vbmi_stub_equivalence {
    use super::intrinsic_models as model;
    use super::*;

    /// Saturation and sign boundaries, the bit-6/bit-7 permute selectors,
    /// index-shaped bytes, and noise.
    fn probes() -> Vec<[u8; 64]> {
        let byte = |i: usize| u8::try_from(i).expect("index below the 64-byte vector width");

        let mut out = vec![[0x00; 64], [0xFF; 64], [0x80; 64], [0x7F; 64], [0x40; 64]];
        out.push(core::array::from_fn(byte));
        out.push(core::array::from_fn(|i| byte(i) | 0x80));
        out.push(core::array::from_fn(|i| byte(i) | 0x40));
        out.push(core::array::from_fn(|i| byte(i % 16)));
        out.push(core::array::from_fn(|i| 0xFF - byte(i)));

        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..8 {
            out.push(core::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                u8::try_from(state >> 56).expect("shifted down to 8 bits")
            }));
        }
        out
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    unsafe fn compare_all() {
        use std::mem::transmute;

        let byte = |i: usize| u8::try_from(i).expect("index below the 64-byte vector width");
        let probes = probes();
        // SAFETY: `__m512i` has no invalid bit patterns, so it and `[u8; 64]`
        // are freely transmutable both ways.
        let bytes = |v: __m512i| -> [u8; 64] { unsafe { transmute::<__m512i, [u8; 64]>(v) } };
        let zmm = |b: [u8; 64]| -> __m512i { unsafe { transmute::<[u8; 64], __m512i>(b) } };

        // Each arm: `real(a, b)` must equal `model(a, b)` for every probe pair.
        macro_rules! same2 {
            ($real:ident, $model:ident, $wrap:expr) => {
                for x in &probes {
                    for y in &probes {
                        let (a, b) = (zmm(*x), zmm(*y));
                        assert_eq!(
                            $wrap($real(a, b)),
                            $wrap(unsafe { model::$model(a, b) }),
                            "{}: a={x:02x?} b={y:02x?}",
                            stringify!($real)
                        );
                    }
                }
            };
        }

        same2!(_mm512_permutexvar_epi8, permutexvar_epi8_model, bytes);
        same2!(
            _mm512_multishift_epi64_epi8,
            multishift_epi64_epi8_model,
            bytes
        );
        same2!(_mm512_maddubs_epi16, maddubs_epi16_model, bytes);
        same2!(_mm512_madd_epi16, madd_epi16_model, bytes);

        for x in &probes {
            let a = zmm(*x);
            assert_eq!(
                _mm512_movepi8_mask(a),
                unsafe { model::movepi8_mask_model(a) },
                "_mm512_movepi8_mask: a={x:02x?}"
            );

            for y in &probes {
                let b = zmm(*y);
                assert_eq!(
                    bytes(_mm512_permutex2var_epi8(a, b, a)),
                    bytes(unsafe { model::permutex2var_epi8_model(a, b, a) }),
                    "_mm512_permutex2var_epi8: a={x:02x?} idx={y:02x?}"
                );
                assert_eq!(
                    bytes(_mm512_ternarylogic_epi32::<0xFE>(a, b, a)),
                    bytes(unsafe { model::ternarylogic_epi32_model::<0xFE>(a, b, a) }),
                    "_mm512_ternarylogic_epi32: a={x:02x?} b={y:02x?}"
                );
            }
        }

        // Masks covering both halves and both ends of the vector.
        for &k in &[
            0u64,
            1,
            0xFFFF_FFFF_FFFF_FFFF,
            0x0000_FFFF_FFFF_FFFF,
            0xAAAA_AAAA_AAAA_AAAA,
        ] {
            let src_bytes: [u8; 64] = core::array::from_fn(|i| byte(i) ^ 0x5A);
            let fill = zmm([0x11; 64]);

            assert_eq!(
                bytes(unsafe { _mm512_mask_loadu_epi8(fill, k, src_bytes.as_ptr().cast()) }),
                bytes(unsafe { model::mask_loadu_epi8_model(fill, k, src_bytes.as_ptr().cast()) }),
                "_mm512_mask_loadu_epi8: k={k:#018x}"
            );
            assert_eq!(
                bytes(unsafe { _mm512_maskz_loadu_epi8(k, src_bytes.as_ptr().cast()) }),
                bytes(unsafe { model::maskz_loadu_epi8_model(k, src_bytes.as_ptr().cast()) }),
                "_mm512_maskz_loadu_epi8: k={k:#018x}"
            );

            let value = zmm(core::array::from_fn(|i| byte(i).wrapping_mul(3)));
            let mut real_dst = [0u8; 64];
            let mut model_dst = [0u8; 64];
            unsafe { _mm512_mask_storeu_epi8(real_dst.as_mut_ptr().cast(), k, value) };
            unsafe { model::mask_storeu_epi8_model(model_dst.as_mut_ptr().cast(), k, value) };
            assert_eq!(real_dst, model_dst, "_mm512_mask_storeu_epi8: k={k:#018x}");
        }
    }

    #[test]
    fn avx512_vbmi_models_match_hardware() {
        if !crate::simd::testutil::has_avx512_vbmi() {
            eprintln!("skipping: host CPU lacks AVX-512-VBMI");
            return;
        }
        unsafe { compare_all() };
    }
}

#[cfg(all(test, miri))]
mod miri_avx512_vbmi_coverage {
    use super::*;
    use crate::simd::testutil::{
        BCRYPT, STD, STD_NO_PAD, URL, URL_NO_PAD, bytes, check_decode_exact, check_encode,
        oracle_encode,
    };

    fn enc(config: &Config, lens: &[usize]) {
        for &len in lens {
            check_encode(config, encode_slice_avx512_vbmi, len);
        }
    }

    // Exact-sized buffers: VBMI stores never overhang, so this is the strictest
    // capacity and also covers the public API's estimate.
    fn dec(config: &Config, lens: &[usize]) {
        for &len in lens {
            check_decode_exact(config, decode_slice_avx512_vbmi, len);
        }
    }

    /// Every tier and handoff, in raw byte lengths. Encode: quad >= 256, single
    /// >= 64, masked (once or twice) below, inline final group. Decode, in
    /// characters: quad >= 260, single >= 68, masked >= 8, inline final group.
    #[test]
    fn miri_avx512_vbmi_tier_boundaries() {
        enc(
            &STD,
            &[
                0, 1, 2, 3, 4, 5, 47, 48, 49, 51, 54, 60, 62, 63, 64, 65, 66, 95, 96, 190, 192,
                193, 240, 255, 256, 257, 259, 384, 448,
            ],
        );
        enc(
            &STD_NO_PAD,
            &[1, 3, 48, 49, 51, 54, 60, 62, 63, 96, 192, 193],
        );
        enc(&URL, &[100]);
        enc(&URL_NO_PAD, &[3, 47, 63, 100, 259]);

        dec(
            &STD,
            &[
                0, 1, 2, 3, 4, 5, 6, 45, 48, 49, 50, 51, 52, 66, 96, 144, 192, 193, 194, 195, 196,
                240, 255, 300, 384, 1000, 1001,
            ],
        );
        dec(
            &STD_NO_PAD,
            &[
                3, 6, 45, 48, 49, 51, 96, 192, 193, 195, 240, 384, 1000, 1001,
            ],
        );
        dec(
            &URL,
            &[
                3, 6, 45, 48, 51, 96, 100, 192, 193, 195, 240, 384, 1000, 1001,
            ],
        );
        dec(&URL_NO_PAD, &[48]);

        // Only the two characters that differ from the standard alphabet.
        let mut dst = [0u8; 48];
        let n = unsafe { decode_slice_avx512_vbmi(&URL_NO_PAD, &b"-_".repeat(32), &mut dst) };
        assert_eq!(n, Ok(48));
        assert!(dst.chunks(3).all(|c| c == [0xFB, 0xFF, 0xBF]));
    }

    /// The streaming tier and its peel, its floor lowered to 1024 under Miri.
    /// Miri checks addressing only: streaming stores become plain stores, so
    /// `vmovntdq` alignment rests on the Kani proofs and the loop's re-test.
    #[test]
    fn miri_avx512_vbmi_stream_tier() {
        // The encoder gates on input bytes, the decoder on characters
        // (768 bytes encode to 1024).
        let enc_lens = [1023, 1024, 1025, 1072, 1280];
        enc(&STD, &enc_lens);
        enc(&STD_NO_PAD, &enc_lens);
        let dec_lens = [765, 768, 771, 810, 960];
        dec(&STD, &dec_lens);
        dec(&URL, &dec_lens);
    }

    /// The peel at every destination misalignment: Miri's allocations are
    /// vector-aligned, so only an offset makes `head` non-zero. Odd offsets
    /// also take the encoder's "can never align" skip.
    #[test]
    fn miri_avx512_vbmi_stream_tier_dst_offsets() {
        const ENC_LEN: usize = 1100;
        const DEC_LEN: usize = 780;

        let enc_input = bytes(ENC_LEN);
        let enc_expected = oracle_encode(&STD, &enc_input);
        let dec_input = bytes(DEC_LEN);
        let dec_encoded = oracle_encode(&STD, &dec_input);

        for off in [0usize, 1, 2, 3, 4, 8, 15, 16, 17, 31, 32, 48, 63] {
            let mut buf = vec![0u8; enc_expected.len() + off];
            unsafe { encode_slice_avx512_vbmi(&STD, &enc_input, &mut buf[off..]) };
            assert_eq!(&buf[off..], enc_expected.as_bytes(), "encode, dst+{off}");

            let mut dbuf = vec![0u8; DEC_LEN + off];
            let n =
                unsafe { decode_slice_avx512_vbmi(&STD, dec_encoded.as_bytes(), &mut dbuf[off..]) };
            assert_eq!(n, Ok(DEC_LEN), "decode length, dst+{off}");
            assert_eq!(&dbuf[off..], &dec_input[..], "decode, dst+{off}");
        }
    }

    /// Both rejection routes in every tier: the 0xFF sentinel, and bytes
    /// `>= 0x80` that alias into the 128-entry table.
    #[test]
    fn miri_avx512_vbmi_decode_error_detection() {
        let mut dst = [0u8; 512];
        for &(len, bad_at, byte, tier) in &[
            (260, 0, b'$', "sentinel, quad tier, first byte"),
            (260, 255, b'$', "sentinel, quad tier, last byte"),
            (68, 63, b'?', "sentinel, single tier"),
            (12, 5, b'?', "sentinel, masked tier"),
            (260, 0, 0x80u8, "high bit, quad tier"),
            (68, 0, 0xFF, "high bit, single tier"),
            (12, 0, 0x80u8, "high bit, masked tier"),
            (68, 65, b'?', "final group"),
        ] {
            let mut input = vec![b'A'; len];
            input[bad_at] = byte;
            let res = unsafe { decode_slice_avx512_vbmi(&STD, &input, &mut dst) };
            assert!(res.is_err(), "missed invalid byte in {tier}");
        }
    }

    /// The masked step's filler must come from the alphabet in play; bcrypt
    /// has no `A`, so a hard-coded filler fails validation here.
    #[test]
    fn miri_avx512_vbmi_custom_alphabet() {
        let lens = [1, 3, 45, 48, 51, 96, 192, 259];
        enc(&BCRYPT, &lens);
        dec(&BCRYPT, &lens);
    }
}

#[cfg(all(test, not(miri)))]
mod avx512_vbmi_hardware_coverage {
    use super::*;
    use crate::simd::testutil::{
        BCRYPT, BCRYPT_NO_PAD, BUILTINS, STD, URL, bytes, check_decode_exact, check_encode,
        check_rejects_invalid, has_avx512_vbmi, oracle_encode,
    };

    macro_rules! require_vbmi {
        () => {
            if !has_avx512_vbmi() {
                eprintln!("skipping: host CPU lacks AVX-512-VBMI");
                return;
            }
        };
    }

    /// Every length through all tiers and handoffs, plus large ones, for every
    /// built-in config and a custom alphabet, decoding into exact buffers.
    #[test]
    fn hw_avx512_vbmi_length_sweep() {
        require_vbmi!();
        let configs = BUILTINS.into_iter().chain([BCRYPT, BCRYPT_NO_PAD]);
        for config in configs {
            for len in (0..=600).chain([1_000, 1_001, 4_099, 100_003]) {
                check_encode(&config, encode_slice_avx512_vbmi, len);
                check_decode_exact(&config, decode_slice_avx512_vbmi, len);
            }
        }
    }

    /// Every non-alphabet byte at the edges of each tier. 300 bytes encode to
    /// 400 characters: one quad, two singles, a masked step of 12, then the
    /// inline final group.
    #[test]
    fn hw_avx512_vbmi_decode_rejects_invalid_in_every_tier() {
        require_vbmi!();
        for config in [STD, URL, BCRYPT] {
            check_rejects_invalid(
                &config,
                decode_slice_avx512_vbmi,
                300,
                &[0, 255, 256, 319, 320, 383, 384, 395, 396, 399],
            );
        }
    }

    /// The streaming tier on silicon, at the gate this machine's LLC selects,
    /// across destination misalignments (odd ones take the encoder's skip).
    #[test]
    fn hw_avx512_vbmi_stream_tier_at_runtime_threshold() {
        require_vbmi!();
        let gate = super::nontemporal_min();
        if gate > 64 << 20 {
            eprintln!("skipping: streaming gate at {gate} bytes is too large to allocate");
            return;
        }

        let lengths = [gate - 1, gate, gate + 1, gate + 129];
        let pool = bytes(gate + 129);

        for off in [0usize, 1, 2, 8, 15, 16, 17, 30, 31] {
            for len in lengths {
                // The encoder gates on input bytes.
                let input = &pool[..len];
                let expected = oracle_encode(&STD, input);
                let mut dst = vec![0u8; expected.len() + off];
                unsafe { encode_slice_avx512_vbmi(&STD, input, &mut dst[off..]) };
                assert_eq!(&dst[off..], expected.as_bytes(), "encode {len}, dst+{off}");

                // The decoder gates on characters: `len`, rounded down to a group.
                let plain = &pool[..len / 4 * 3];
                let encoded = oracle_encode(&STD, plain);
                let mut out = vec![0u8; plain.len() + off];
                let n =
                    unsafe { decode_slice_avx512_vbmi(&STD, encoded.as_bytes(), &mut out[off..]) };
                assert_eq!(n, Ok(plain.len()), "decode length {len}, dst+{off}");
                assert_eq!(&out[off..], plain, "decode {len}, dst+{off}");
            }
        }
    }
}
