python generate.py \
        --prompt "A dog is playing outside" \
        --model_path ../ckpt/cogvideox-2b-infer \
        --generate_type t2v \
        --upsampled


# python generate.py --prompt "An inflated basketball bounces rhythmically on an outdoor basketball court." --model_path ..\ckpt\cogvideox-5b --lora_path .\VideoREPA_5B --generate_type t2v --seed 42