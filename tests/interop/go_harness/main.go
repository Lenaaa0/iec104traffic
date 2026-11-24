// Command interop-harness is the third-party IEC 60870-5-104 peer used by
// the TrafficLLM interoperability tests.
//
// It uses github.com/otfabric/go-iec104 — an independent, MIT-licensed Go
// implementation of IEC 60870-5-104 — and speaks the protocol over a real TCP
// socket. It is deliberately kept separate from the Python generator: it
// never imports or links against the project's own encoder.
//
// Two roles:
//
//   - "client": connect to a listener, complete STARTDT act/con, send the
//     ASDUs given in the job file, then wait for the peer's acknowledgements
//     and close.
//   - "server": listen on a TCP port, answer STARTDT act with STARTDT con,
//     send the ASDUs given in the job file to every started session, and
//     acknowledge what the peer sends.
//
// Every ASDU the harness sends and every ASDU it receives is written to the
// result JSON, so the Python side can compare the third-party parser's view
// of the wire against the project's own view.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/otfabric/go-iec104/apci"
	"github.com/otfabric/go-iec104/asdu"
	"github.com/otfabric/go-iec104/client"
	"github.com/otfabric/go-iec104/server"
)

// listen opens a TCP listener on addr.
func listen(addr string) (net.Listener, error) {
	return net.Listen("tcp", addr)
}

// ---------------------------------------------------------------------------
// Job / result format
// ---------------------------------------------------------------------------

// JobSpec is one ASDU the harness must put on the wire.
type JobSpec struct {
	TypeID   int     `json:"type_id"`
	Cause    int     `json:"cause"`
	Negative bool    `json:"negative"`
	Test     bool    `json:"test"`
	Origin   int     `json:"originator"`
	CA       int     `json:"ca"`
	IOA      int     `json:"ioa"`
	Value    float64 `json:"value"`
	Quality  int     `json:"quality"`
	// QOI is the qualifier of interrogation (C_IC_NA_1).
	QOI int `json:"qoi"`
	// QL is the command qualifier of a command (C_SC_NA_1, C_DC_NA_1).
	QL int `json:"ql"`
	// DoublePoint selects the DPI value (0..3) for M_DP_NA_1.
	DoublePoint int `json:"double_point"`
}

// JobFile is the harness input.
type JobFile struct {
	Role    string    `json:"role"`
	Addr    string    `json:"addr"`
	Port    int       `json:"port"`
	Timeout int       `json:"timeout_seconds"`
	ASDUs   []JobSpec `json:"asdus"`
	// Expect is the number of ASDUs the peer is expected to send. The client
	// waits until it has received that many before it stops the data transfer.
	// Zero means "do not wait".
	Expect int `json:"expect"`
}

// ObservedASDU is one ASDU the harness decoded off the wire.
type ObservedASDU struct {
	TypeID     int             `json:"type_id"`
	TypeName   string          `json:"type_name"`
	Cause      int             `json:"cause"`
	CauseName  string          `json:"cause_name"`
	Negative   bool            `json:"negative"`
	Test       bool            `json:"test"`
	Originator int             `json:"originator"`
	CA         int             `json:"ca"`
	IOA        int             `json:"ioa"`
	Value      json.RawMessage `json:"value,omitempty"`
	Quality    int             `json:"quality"`
	QOI        int             `json:"qoi,omitempty"`
	QL         int             `json:"ql,omitempty"`
}

// Result is the harness output.
type Result struct {
	Role           string        `json:"role"`
	OK             bool          `json:"ok"`
	Error          string        `json:"error,omitempty"`
	State          string        `json:"state,omitempty"`
	Sent           []ObservedASDU `json:"sent"`
	Received       []ObservedASDU `json:"received"`
	StartDTActSent bool          `json:"startdt_act_sent"`
	StartDTConSeen bool          `json:"startdt_con_seen"`
	StopDTSent     bool          `json:"stopdt_sent"`
	Connected      bool          `json:"connected"`
	HandshakeOK    bool          `json:"handshake_ok"`
	ElapsedMS      int64         `json:"elapsed_ms"`
}

// ---------------------------------------------------------------------------
// ASDU construction / observation
// ---------------------------------------------------------------------------

func buildObject(spec JobSpec) (asdu.InformationObject, error) {
	switch asdu.TypeID(spec.TypeID) {
	case asdu.M_SP_NA_1:
		return asdu.SinglePoint{
			IOA:     asdu.IOA(spec.IOA),
			Value:   spec.Value != 0,
			Quality: asdu.Quality(spec.Quality),
		}, nil
	case asdu.M_DP_NA_1:
		return asdu.DoublePoint{
			IOA:     asdu.IOA(spec.IOA),
			Value:   asdu.DoubleState(spec.DoublePoint),
			Quality: asdu.Quality(spec.Quality),
		}, nil
	case asdu.M_ME_NA_1:
		return asdu.MeasuredNormalized{
			IOA:     asdu.IOA(spec.IOA),
			Value:   asdu.NormalizedFromFloat(spec.Value),
			Quality: asdu.Quality(spec.Quality),
		}, nil
	case asdu.M_ME_NB_1:
		return asdu.MeasuredScaled{
			IOA:     asdu.IOA(spec.IOA),
			Value:   int16(spec.Value),
			Quality: asdu.Quality(spec.Quality),
		}, nil
	case asdu.M_ME_NC_1:
		return asdu.MeasuredFloat{
			IOA:     asdu.IOA(spec.IOA),
			Value:   float32(spec.Value),
			Quality: asdu.Quality(spec.Quality),
		}, nil
	case asdu.M_IT_NA_1:
		return asdu.IntegratedTotal{
			IOA:      asdu.IOA(spec.IOA),
			Value:    int32(spec.Value),
			Sequence: uint8(spec.Quality & 0x1F),
			Carry:    spec.Quality&0x20 != 0,
			Adjusted: spec.Quality&0x40 != 0,
			Invalid:  spec.Quality&0x80 != 0,
		}, nil
	case asdu.C_SC_NA_1:
		return asdu.SingleCommand{
			IOA:       asdu.IOA(spec.IOA),
			Value:     spec.Value != 0,
			Qualifier: asdu.CommandQualifier(spec.QL),
		}, nil
	case asdu.C_DC_NA_1:
		return asdu.DoubleCommand{
			IOA:       asdu.IOA(spec.IOA),
			Value:     asdu.DoubleState(spec.DoublePoint),
			Qualifier: asdu.CommandQualifier(spec.QL),
		}, nil
	case asdu.C_SE_NA_1:
		return asdu.SetpointNormalized{
			IOA:       asdu.IOA(spec.IOA),
			Value:     asdu.NormalizedFromFloat(spec.Value),
			Qualifier: uint8(spec.QL),
		}, nil
	case asdu.C_SE_NB_1:
		return asdu.SetpointScaled{
			IOA:       asdu.IOA(spec.IOA),
			Value:     int16(spec.Value),
			Qualifier: uint8(spec.QL),
		}, nil
	case asdu.C_IC_NA_1:
		return asdu.Interrogation{
			IOA:       asdu.IOA(spec.IOA),
			Qualifier: asdu.QOI(spec.QOI),
		}, nil
	default:
		return nil, fmt.Errorf("harness 不支持构造 TypeID %d", spec.TypeID)
	}
}

func buildASDU(spec JobSpec) (*asdu.ASDU, error) {
	obj, err := buildObject(spec)
	if err != nil {
		return nil, err
	}
	a := asdu.New(asdu.Cause(spec.Cause), asdu.CommonAddr(spec.CA), obj)
	a.Type = asdu.TypeID(spec.TypeID)
	a.Negative = spec.Negative
	a.Test = spec.Test
	a.Originator = uint8(spec.Origin)
	return a, nil
}

// observe converts a decoded ASDU into the flat JSON shape.
func observe(a *asdu.ASDU) ObservedASDU {
	o := ObservedASDU{
		TypeID:     int(a.Type),
		TypeName:   a.Type.String(),
		Cause:      int(a.Cause),
		CauseName:  a.Cause.String(),
		Negative:   a.Negative,
		Test:       a.Test,
		Originator: int(a.Originator),
		CA:         int(a.CommonAddr),
	}
	for _, obj := range a.Objects {
		o.IOA = int(obj.Address())
		switch v := obj.(type) {
		case asdu.SinglePoint:
			o.Value = json.RawMessage(strconv.FormatBool(v.Value))
			o.Quality = int(v.Quality)
		case asdu.DoublePoint:
			o.Value = json.RawMessage(strconv.Itoa(int(v.Value)))
			o.Quality = int(v.Quality)
		case asdu.MeasuredNormalized:
			o.Value = json.RawMessage(strconv.FormatFloat(v.Value.Float64(), 'g', -1, 64))
			o.Quality = int(v.Quality)
		case asdu.MeasuredScaled:
			o.Value = json.RawMessage(strconv.Itoa(int(v.Value)))
			o.Quality = int(v.Quality)
		case asdu.MeasuredFloat:
			o.Value = json.RawMessage(strconv.FormatFloat(float64(v.Value), 'g', -1, 32))
			o.Quality = int(v.Quality)
		case asdu.IntegratedTotal:
			o.Value = json.RawMessage(strconv.Itoa(int(v.Value)))
			o.Quality = int(v.Sequence)
			if v.Carry {
				o.Quality |= 0x20
			}
			if v.Adjusted {
				o.Quality |= 0x40
			}
			if v.Invalid {
				o.Quality |= 0x80
			}
		case asdu.SingleCommand:
			o.Value = json.RawMessage(strconv.FormatBool(v.Value))
			o.QL = int(v.Qualifier)
		case asdu.DoubleCommand:
			o.Value = json.RawMessage(strconv.Itoa(int(v.Value)))
			o.QL = int(v.Qualifier)
		case asdu.SetpointNormalized:
			o.Value = json.RawMessage(strconv.FormatFloat(v.Value.Float64(), 'g', -1, 64))
			o.QL = int(v.Qualifier)
		case asdu.SetpointScaled:
			o.Value = json.RawMessage(strconv.Itoa(int(v.Value)))
			o.QL = int(v.Qualifier)
		case asdu.Interrogation:
			o.Value = json.RawMessage(strconv.Itoa(int(v.Qualifier)))
			o.QOI = int(v.Qualifier)
		}
	}
	return o
}

// ---------------------------------------------------------------------------
// Roles
// ---------------------------------------------------------------------------

func runClient(job JobFile) *Result {
	res := &Result{Role: "client"}
	start := time.Now()

	timeout := time.Duration(job.Timeout) * time.Second
	if timeout <= 0 {
		timeout = 20 * time.Second
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	var mu sync.Mutex
	handler := client.HandlerFunc(func(a *asdu.ASDU) {
		mu.Lock()
		defer mu.Unlock()
		res.Received = append(res.Received, observe(a))
	})

	addr := job.Addr
	if addr == "" {
		addr = fmt.Sprintf("127.0.0.1:%d", job.Port)
	}

	// Keep the protocol timers short so a missing peer fails fast.
	params := apci.DefaultParams()
	params.T1 = 3 * time.Second
	params.T2 = 2 * time.Second
	params.T3 = 0 // no idle test frames

	c, err := client.New(addr,
		client.WithParams(params),
		client.WithHandler(handler),
		client.WithOriginator(0),
		client.WithRequestTimeout(timeout),
	)
	if err != nil {
		res.Error = fmt.Sprintf("创建客户端失败: %v", err)
		return res
	}
	defer c.Close()

	if err := c.Connect(ctx); err != nil {
		res.Error = fmt.Sprintf("连接失败: %v", err)
		res.State = c.State().String()
		res.ElapsedMS = time.Since(start).Milliseconds()
		return res
	}
	res.Connected = true
	res.StartDTActSent = true
	res.StartDTConSeen = true
	res.HandshakeOK = true
	res.State = c.State().String()

	for _, spec := range job.ASDUs {
		a, err := buildASDU(spec)
		if err != nil {
			res.Error = err.Error()
			return res
		}
		if err := c.Send(ctx, a); err != nil {
			res.Error = fmt.Sprintf("发送 ASDU 失败: %v", err)
			return res
		}
		mu.Lock()
		res.Sent = append(res.Sent, observe(a))
		mu.Unlock()
		// Give the peer a moment to answer, so S-frame acknowledgements flow.
		time.Sleep(20 * time.Millisecond)
	}

	// Wait for the peer to send its ASDUs, if the job expects any.
	if job.Expect > 0 {
		deadline := time.Now().Add(timeout)
		for {
			mu.Lock()
			got := len(res.Received)
			mu.Unlock()
			if got >= job.Expect {
				break
			}
			if time.Now().After(deadline) {
				res.Error = fmt.Sprintf("等待对端 ASDU 超时: 期望 %d 实际 %d", job.Expect, got)
				return res
			}
			time.Sleep(20 * time.Millisecond)
		}
	}

	// Stop the data transfer cleanly.
	if err := c.StopDT(ctx); err != nil {
		res.Error = fmt.Sprintf("StopDT 失败: %v", err)
		return res
	}
	res.StopDTSent = true

	// Let the peer finish its acknowledgements.
	time.Sleep(200 * time.Millisecond)

	res.OK = res.Error == ""
	res.State = c.State().String()
	res.ElapsedMS = time.Since(start).Milliseconds()
	return res
}

func runServer(job JobFile) *Result {
	res := &Result{Role: "server"}
	start := time.Now()

	timeout := time.Duration(job.Timeout) * time.Second
	if timeout <= 0 {
		timeout = 20 * time.Second
	}

	port := job.Port
	if port == 0 {
		port = 2404
	}
	addr := job.Addr
	if addr == "" {
		addr = fmt.Sprintf("127.0.0.1:%d", port)
	}

	var mu sync.Mutex
	handler := server.HandlerFunc(func(s *server.Session, a *asdu.ASDU) {
		mu.Lock()
		defer mu.Unlock()
		res.Received = append(res.Received, observe(a))
		// Acknowledge the request so the controlling station sees an answer.
		_ = s.Confirm(a)
	})

	params := apci.DefaultParams()
	params.T1 = 3 * time.Second
	params.T2 = 2 * time.Second
	params.T3 = 0

	srv, err := server.New(handler, server.WithParams(params))
	if err != nil {
		res.Error = fmt.Sprintf("创建服务端失败: %v", err)
		return res
	}

	ready := make(chan struct{})
	var once sync.Once
	go func() {
		once.Do(func() { close(ready) })
	}()

	ln, err := listen(addr)
	if err != nil {
		res.Error = fmt.Sprintf("监听失败: %v", err)
		return res
	}
	defer ln.Close()

	res.Connected = true
	res.State = "listening"

	serveErr := make(chan error, 1)
	go func() {
		serveErr <- srv.Serve(ln)
	}()

	// Give the server a moment to be ready, then push the ASDUs.
	time.Sleep(300 * time.Millisecond)

	deadline := time.Now().Add(timeout)
	for {
		sessions := srv.Sessions()
		started := false
		for _, s := range sessions {
			if s.Started() {
				started = true
				break
			}
		}
		if started {
			break
		}
		if time.Now().After(deadline) {
			res.Error = "等待对端进入数据传输状态超时"
			_ = srv.Close()
			return res
		}
		time.Sleep(50 * time.Millisecond)
	}

	res.HandshakeOK = true
	res.StartDTConSeen = true

	// Send the job's ASDUs to every started session.
	for _, spec := range job.ASDUs {
		a, err := buildASDU(spec)
		if err != nil {
			res.Error = err.Error()
			_ = srv.Close()
			return res
		}
		n, err := srv.Broadcast(context.Background(), a)
		if err != nil && n == 0 {
			res.Error = fmt.Sprintf("广播 ASDU 失败: %v", err)
			_ = srv.Close()
			return res
		}
		mu.Lock()
		res.Sent = append(res.Sent, observe(a))
		mu.Unlock()
		time.Sleep(30 * time.Millisecond)
	}

	// Wait for the peer to acknowledge and close.
	time.Sleep(700 * time.Millisecond)

	_ = srv.Close()
	select {
	case <-serveErr:
	case <-time.After(2 * time.Second):
	}

	res.OK = res.Error == ""
	res.ElapsedMS = time.Since(start).Milliseconds()
	return res
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "用法: interop-harness <job.json> <result.json>")
		os.Exit(2)
	}
	jobPath := os.Args[1]
	resultPath := os.Args[2]

	raw, err := os.ReadFile(jobPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "读取作业文件失败: %v\n", err)
		os.Exit(2)
	}
	var job JobFile
	if err := json.Unmarshal(raw, &job); err != nil {
		fmt.Fprintf(os.Stderr, "解析作业文件失败: %v\n", err)
		os.Exit(2)
	}

	var res *Result
	switch job.Role {
	case "client":
		res = runClient(job)
	case "server":
		res = runServer(job)
	default:
		fmt.Fprintf(os.Stderr, "未知角色: %s\n", job.Role)
		os.Exit(2)
	}

	out, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "序列化结果失败: %v\n", err)
		os.Exit(2)
	}
	if err := os.WriteFile(resultPath, out, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "写入结果失败: %v\n", err)
		os.Exit(2)
	}
	if !res.OK {
		os.Exit(1)
	}
}
