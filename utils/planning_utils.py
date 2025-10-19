import torch
from torch.nn.utils.rnn import pad_sequence
def get_qwen_planning_input_ids_for_training(
    language_instruction,
    prompt_builder,
    tokenizer,
    device="cuda:0",
    perform_langauge_planning=False,
    perform_visual_planning=False,
    visual_planning_tokenizer=None
):  
    # a batch of inputs
    language_planning_input_ids_batch = []
    visual_planning_input_ids_batch = []
    for lang in language_instruction:
        # clear the prompt builder
        prompt_builder.prompt = ""
        prompt_builder.turn_count = 0
        conversation = []
        conversation.extend(
            [
                {"from": "human", "value": f"What action should the robot take to {lang}?"},
            ]
        )
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])
        if perform_langauge_planning:
            language_planning_input_ids = tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
            language_planning_input_ids = torch.tensor(language_planning_input_ids).to(device)
            language_planning_input_ids_batch.append(language_planning_input_ids)

        if perform_visual_planning:
            visual_planning_input_ids = visual_planning_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
            visual_planning_input_ids = torch.tensor(visual_planning_input_ids).to(device)
            visual_planning_input_ids_batch.append(visual_planning_input_ids)

    # pad sequence
    if perform_langauge_planning:
        language_planning_input_ids = pad_sequence(language_planning_input_ids_batch, batch_first=True, padding_value=tokenizer.pad_token_id)
        language_planning_input_ids = language_planning_input_ids.to(device)
        language_planning_attention_mask = language_planning_input_ids.ne(tokenizer.pad_token_id).long()
        language_planning_attention_mask = language_planning_attention_mask.to(device)
    else:
        language_planning_input_ids, language_planning_attention_mask = None, None
        
    if perform_visual_planning:
        visual_planning_input_ids = pad_sequence(visual_planning_input_ids_batch, batch_first=True, padding_value=visual_planning_tokenizer.pad_token_id)
        visual_planning_input_ids = visual_planning_input_ids.to(device)
        visual_planning_attention_mask = visual_planning_input_ids.ne(visual_planning_tokenizer.pad_token_id).long()
        visual_planning_attention_mask = visual_planning_attention_mask.to(device)
    else:
        visual_planning_input_ids, visual_planning_attention_mask = None, None

    return language_planning_input_ids, language_planning_attention_mask, visual_planning_input_ids, visual_planning_attention_mask